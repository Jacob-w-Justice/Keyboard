# ASR4ALL Medium model notice

This application packages the ASR4ALL Medium XNNPACK INT8 model from FUTO's `futo-org/asr4all-m` repository. The model weights use the FUTO Model Weights Ethical Use 1.0 license. The model license is shipped inside the APK at `assets/LICENSE`.

Model source and model card: https://huggingface.co/futo-org/asr4all-m

The model bundle is kept in the ignored local directory `app/asr4all-medium/`; Gradle downloads the pinned model revision into that directory when building. Model weights are separate from this application's source code. Review the model license before redistributing APKs containing the model.
