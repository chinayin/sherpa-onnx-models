# Verification Audio Fixtures

Self-hosted test audio clips vendored from the official Apache-2.0 `k2-fsa/sherpa-onnx` Qwen3-ASR test set (`csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/test_wavs/`) so CI runtime verification gates have zero external URL dependencies.

| File | Language / Type | Reference Transcript |
| :--- | :--- | :--- |
| `verify_zh.wav` (`noise2.wav`) | Chinese (noisy) | 拨号，请再说一次，请说出您要拨打的号码。幺三五八幺八八七五七。一三五八二八八八幺八八。纠正纠正。九六九。纠正纠正，不是九六。 |
| `verify_multilingual.wav` (`codeswitch.wav`) | Multilingual (EN/FR/IT/ES) | I'm alone, all by myself. Je suis tout seul. Sono tutto. Estoy solo. |
