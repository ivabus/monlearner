"""Inference data flow for the checkpoint's encoders and prediction heads."""

import torch
from torch import nn

from import_model import (
    CalibratedVisualImportMoE, EmbeddingRatingImportHead, KernelRidgeImportHead, RatingImportHead,
    StackedVisualImportMoE, VisualImportMoE, build_image_rating, build_import_regressor,
)
from import_regressor import ImportRegressorEnsemble, TwoHeadRegressorEnsemble
from model import BACKBONES, FUSION_BLOCKS, FUSION_PRESETS, LEGACY_BLOCKS, SeparateMLPHead, build_score_head


def graph_layer(label, detail="", name=None, width=None, sources=()):
    return {"label": label, "detail": detail, "name": name, "width": width, "sources": sources}


def module_layers(head, prefix="", *, shared_score=False, skip_sigmoid=False):
    width = None
    result = []
    for name, module in head.named_children():
        if isinstance(module, nn.Dropout) or (skip_sigmoid and isinstance(module, nn.Sigmoid)):
            continue
        detail = ""
        if isinstance(module, nn.LayerNorm):
            width = module.normalized_shape[0]
        elif isinstance(module, nn.Linear):
            width = 1 if shared_score and module.out_features == 2 else module.out_features
            detail = f"{module.in_features} → {width}"
        shared = "shared." if shared_score and score_layer_shared(False, module) else ""
        result.append(graph_layer(type(module).__name__, detail, f"{prefix}{shared}{name}", width))
    return result


def score_layers(head, axis, prefix=""):
    separate = isinstance(head, SeparateMLPHead)
    if separate:
        head = getattr(head, axis)
    return module_layers(head, prefix, shared_score=not separate)


def score_layer_shared(separate, module):
    return not separate and (
        isinstance(module, nn.LayerNorm) or isinstance(module, nn.GELU)
        or isinstance(module, nn.Linear) and module.out_features != 2
    )


def regressor_layers(head, prefix="", *, member_scores=False):
    return module_layers(head, prefix, skip_sigmoid=not member_scores)


def rating_layers(member, prefix, context, rating):
    width = member.rating.embedding_dim
    detail = f"Rating · {member.rating.num_embeddings} + {width}" if getattr(member, "xy_dim", 2) == 0 else ""
    return [
        graph_layer("Эмбеддинг rating", str(width), f"{prefix}rating", width, (rating,)),
        graph_layer("Concat + one-hot", detail, sources=(context, rating)),
    ]


def linear_layer(name, module):
    return graph_layer("Linear", f"{module.in_features} → {module.out_features}", name, module.out_features)


class ModelGraph:
    def __init__(self, backbone, size, blocks):
        self.nodes = []
        self.add("image", "Изображение", tone="io", detail=f"{size} × {size}")
        preset = FUSION_PRESETS.get(backbone)
        dino = BACKBONES[preset.dino_backbone if preset else backbone]
        dimension = (len(blocks) if blocks else len(LEGACY_BLOCKS) * 2) * dino.token_dim
        self.add("dino", dino.label, "image", tone="encoder", detail=f"Эмбеддинг · {dimension}")
        self.features, self.dimension = "dino", dimension
        if preset:
            self.add("siglip", preset.label.split(" + ")[1], "image", tone="encoder",
                     detail=f"Эмбеддинг · {preset.siglip_dim}")
            self.dimension += preset.siglip_dim
            self.features = self.add("features", "Объединение", "dino", "siglip", tone="encoder",
                                     layers=[graph_layer("LayerNorm + Concat", str(self.dimension))])

    def add(self, id, label, *inputs, tone="layer", detail="", layers=()):
        self.nodes.append({"id": id, "label": label, "inputs": inputs, "tone": tone, "detail": detail, "layers": layers})
        return id

    def axis(self, head, axis, label):
        source = self.features
        group = []
        stages = []
        for layer in score_layers(head, axis):
            if layer["label"] == "Linear" and any(item["label"] == "Linear" for item in group):
                stages.append(group)
                group = []
            group.append(layer)
        stages.append(group)
        for index, stage in enumerate(stages):
            title = "Выходной слой" if index == len(stages) - 1 else f"Скрытый слой {index + 1}"
            source = self.add(f"axis.{index}", title, source, layers=stage)
        self.add("output", f"Оценка {axis.upper()}", source, tone="io", detail=label, layers=[
            graph_layer("Шкала оценки", "−10…+10"),
        ])
        return self.nodes

    def regression_output(self, members, *, rank=False):
        source = self.add("rankAggregate" if rank else "aggregate", "Ансамбль Rank" if rank else "Ансамбль регрессора",
                          *members, tone="merge", layers=[graph_layer("Среднее выходов", str(len(members)))])
        self.add("rankOutput" if rank else "output", "Rank" if rank else "Оценка импорта", source, tone="io",
                 layers=[graph_layer("Шкала оценки", "−10…+10", None if rank else "output", 1)])

    def two_head_regressor(self, head, context, scores, rating):
        imports, ranks = [], []
        for index, member in enumerate(head.members):
            prefix = f"members.{index}."
            trunk = self.add(prefix.rstrip("."), f"Участник {index + 1}", context, rating, layers=[
                *rating_layers(member, prefix, context, rating),
                *module_layers(member.trunk, f"{prefix}trunk."),
            ])
            rank = self.add(f"{prefix}rank", "Логит Rank", trunk,
                            layers=[linear_layer(f"{prefix}rank_head", member.rank_head)])
            residual = self.add(f"{prefix}residual", "Остаток импорта", trunk,
                                layers=[linear_layer(f"{prefix}import_residual", member.import_residual)])
            # MetaMLP consumes the raw rank logit, before the per-member sigmoid.
            meta = self.add(f"{prefix}meta", "MetaMLP", *scores, rank, rating, layers=[
                graph_layer("Concat", ("X/Y + " if scores else "") + "логит Rank + one-hot rating",
                            width=len(scores) + 1 + member.rating.num_embeddings),
                *module_layers(member.meta_head, f"{prefix}meta_head."),
            ])
            imports.append(self.add(f"{prefix}sum", "Импорт", meta, residual, tone="merge", layers=[
                graph_layer("Сумма логитов", width=1), graph_layer("Sigmoid", "0…1", width=1),
            ]))
            ranks.append(self.add(f"{prefix}rankScore", "Rank", rank,
                                  layers=[graph_layer("Sigmoid", "0…1", width=1)]))
        self.regression_output(ranks, rank=True)
        self.regression_output(imports)
        return self.nodes

    def import_model(self, head, saved):
        features, context = self.features, self.features
        scores = []
        if isinstance(head, TwoHeadRegressorEnsemble) and getattr(head, "xy_dim", 2) == 0:
            context = self.add("context", "Признаки импорта", features, tone="merge",
                               layers=[graph_layer("Эмбеддинг", str(self.dimension), "context", self.dimension)])
        elif not isinstance(head, EmbeddingRatingImportHead):
            scores = [
                self.add(f"score.{axis}", f"Модель {axis.upper()}", features, tone="encoder",
                         detail=f"Оценка {axis.upper()}")
                for axis in ("x", "y")
            ]
            context = self.add("context", "Признаки импорта", features, *scores, tone="merge",
                               layers=[graph_layer("Эмбеддинг + X/Y", name="context", width=self.dimension + 2)])

        if isinstance(head, RatingImportHead):
            if classifier := saved.get("image_rating"):
                with torch.device("meta"):
                    rating_head = build_image_rating(classifier["widths"], self.dimension)
                rating = self.add("rating", "Классификатор rating", features,
                                  layers=[*regressor_layers(rating_head, "image_rating."), graph_layer("Argmax")])
            else:
                rating = self.add("rating", "Rating", tone="io", detail="Неизвестный класс")

        if isinstance(head, TwoHeadRegressorEnsemble):
            return self.two_head_regressor(head, context, scores, rating)

        output_layers = []
        if isinstance(head, EmbeddingRatingImportHead):
            source = self.add("classifier", "Классификатор импорта", features, rating,
                              layers=[graph_layer("Concat + one-hot"), *regressor_layers(head.head, "head.")])
        elif isinstance(head, KernelRidgeImportHead):
            source = self.add("kernel", "Ядерная ridge-регрессия", context, rating, layers=[
                graph_layer("L2-нормализация эмбеддингов + X/Y и one-hot rating"),
                graph_layer("RBF", f"γ={head.gamma:g} · {len(head.alpha)} опорных примеров"),
                graph_layer("Взвешенная сумма"),
            ])
            output_layers.append(graph_layer("Калибровка Platt"))
        elif isinstance(head, RatingImportHead):
            mixture = isinstance(head, VisualImportMoE)
            regression = isinstance(head, ImportRegressorEnsemble)
            members = []
            for index, member in enumerate(head.members):
                prefix = f"members.{index}."
                members.append(self.add(
                    prefix.rstrip("."), f"{'Эксперт' if mixture else 'Участник'} {index + 1}", context, rating,
                    layers=[*rating_layers(member, prefix, context, rating),
                            *regressor_layers(member.head, f"{prefix}head.", member_scores=regression)],
                ))
            if regression:
                self.regression_output(members)
                return self.nodes
            if mixture:
                route = self.add("route", "Маршрутизация", features, tone="merge", layers=[
                    graph_layer("Сходство с центроидами", str(len(members))),
                    graph_layer("Top-k", str(head.neighbors)),
                ])
                stack_experts = isinstance(head, StackedVisualImportMoE) and head.stack.signal_source == "experts"
                if stack_experts:
                    layers = [graph_layer("Сортировка по сходству"), graph_layer("Sigmoid по экспертам")]
                elif isinstance(head, CalibratedVisualImportMoE):
                    layers = [graph_layer("Среднее Top-k логитов")]
                    output_layers.append(graph_layer("Калибровка Platt"))
                else:
                    layers = [graph_layer("Взвешенная сумма Top-k")]
                    if isinstance(head, StackedVisualImportMoE):
                        layers.append(graph_layer("Sigmoid"))
                source = self.add("aggregate", "Выходы экспертов", *members, route, tone="merge", layers=layers)
                if isinstance(head, StackedVisualImportMoE):
                    inputs = (source, features, rating) if head.stack.use_context else (source,)
                    source = self.add("stack", "Итоговая MLP", *inputs,
                                      layers=[graph_layer("Сигналы в −1…+1"),
                                              *regressor_layers(head.stack.head, "stack.head.")])
            else:
                source = self.add("aggregate", "Ансамбль", *members, tone="merge",
                                  layers=[graph_layer("Среднее логитов", str(len(members)))])
                if head.platt is not None:
                    output_layers.append(graph_layer("Калибровка Platt"))
        else:
            source = self.add("classifier", "Классификатор импорта", context, layers=regressor_layers(head))
        self.add("output", "Вероятность импорта", source, tone="io",
                 layers=[*output_layers, graph_layer("Sigmoid", "0…1", "output", 1)])
        return self.nodes


def model_graphs(kind, saved, backbone, size):
    score = saved if kind == "xy" else saved.get("score_model")
    with torch.device("meta"):
        if kind == "import":
            regressor = build_import_regressor(saved, BACKBONES[backbone].token_dim)
        if kind == "import" and getattr(regressor, "xy_dim", 2) == 0:
            blocks = tuple(saved.get("blocks") or FUSION_BLOCKS)
        else:
            scorer, blocks = build_score_head(score, backbone, size)
    if kind == "xy":
        return {axis: ModelGraph(backbone, size, blocks).axis(scorer, axis, score["axes"][axis]) for axis in ("x", "y")}
    return {"import": ModelGraph(backbone, size, blocks).import_model(regressor, saved)}
