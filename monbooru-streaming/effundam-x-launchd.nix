# Merge into launchd.daemons in machines/effundam-x/services.nix.
# The first cutover reuses the running weights, model binary and LMDB data.
let
  home = "/Users/ivabus";
  base = "${home}/mon";
  release = "${base}/scorer-release";
  recommendation = "${base}/monbooru-recommendation";
  db = "${base}/monembeddb";
  tokenFile = "${recommendation}/scorer.token";
  identity = {
    UserName = "ivabus";
    GroupName = "staff";
    RunAtLoad = true;
    KeepAlive = true;
    ThrottleInterval = 10;
  };
in
{
  monlearner-scorer.serviceConfig = identity // {
    ProgramArguments = [
      "${release}/launch-scorer.sh"
      "--device"
      "metal"
      "--dtype"
      "fp16"
      "--embedding-batch"
      "1"
      "--http"
      "127.0.0.1:18457"
      "2"
      tokenFile
    ];
    WorkingDirectory = recommendation;
    StandardOutPath = "${recommendation}/scorer.out.log";
    StandardErrorPath = "${recommendation}/scorer.err.log";
    EnvironmentVariables = {
      HOME = home;
      MONEMBEDDB_URL = "http://127.0.0.1:18458";
    };
  };
  monembeddb.serviceConfig = identity // {
    ProgramArguments = [ "${db}/monembeddb" "serve" ];
    WorkingDirectory = db;
    StandardOutPath = "${db}/logs/out.log";
    StandardErrorPath = "${db}/logs/err.log";
    EnvironmentVariables = {
      HOME = home;
      MONEMBEDDB_BIND = "127.0.0.1:18458";
      MONEMBEDDB_DIR = "${db}/data";
      MONEMBEDDB_DISABLE_SIMILAR = "1";
      MONEMBEDDB_RUNTIME_TOKEN_FILE = tokenFile;
      MONEMBEDDB_RUNTIME_URL = "http://127.0.0.1:18457";
    };
  };
}
