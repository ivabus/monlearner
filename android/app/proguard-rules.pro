# Keep Kotlinx Serialization generated serializers & companion objects
-keepattributes *Annotation*, InnerClasses, Signature, EnclosingMethod
-dontnote kotlinx.serialization.AnnotationsKt
-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}
-keep,includedescriptorclasses class dev.ivabus.monlearner.**$$serializer { *; }
-keepclassmembers class dev.ivabus.monlearner.** {
    *** Companion;
}
-keepclasseswithmembers class dev.ivabus.monlearner.** {
    kotlinx.serialization.KSerializer serializer(...);
}
-keep @kotlinx.serialization.Serializable class dev.ivabus.monlearner.** { *; }

# Keep OkHttp / Conscrypt optional platform warnings quiet
-dontwarn org.bouncycastle.**
-dontwarn org.conscrypt.**
-dontwarn org.openjsse.**

