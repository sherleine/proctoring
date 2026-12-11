"""Candidate speaker-embedding models: where each comes from, its checksum, and its licence as verified on 2026-12-07.

Licence fields record what was verified, not legal advice. "training_data_terms" flags training-data terms that may
affect commercial use independently of the weight licence (see docs/evaluation/speaker-models.md).
"""
from dataclasses import dataclass, field

SHERPA_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
# ReDimNet2 is loaded through torch.hub; the code is pinned to this commit (it runs locally, so it is never "latest").
REDIMNET2_REPO = "PalabraAI/redimnet2"
REDIMNET2_COMMIT = "2a8d15f65b1dfb5d73fede2f11ee42bcccca3035"


@dataclass(frozen=True)
class Candidate:
    id: str
    family: str
    runtime: str                      # "sherpa" (ONNX via sherpa-onnx), "redimnet2" (torch.hub), "speechbrain"
    checkpoint: str                   # exact upstream checkpoint
    training_data: str
    weights_licence: str
    training_data_terms: str
    commercial: str                   # "allowed", "allowed-with-review", "restricted", "unverified"
    file: str | None = None           # sherpa: file name in models/speaker
    sha256: str | None = None
    options: dict = field(default_factory=dict)

    @property
    def url(self) -> str | None:
        return SHERPA_RELEASE + self.file if self.runtime == "sherpa" and self.file else None


VOXCELEB_TERMS = ("VoxCeleb: metadata CC BY-SA 4.0; audio from YouTube, no stated terms for commercial use or for "
                  "trained models - legal review")
CANDIDATES = [
    Candidate("campplus-vox-en", "CAM++ (3D-Speaker) - current baseline", "sherpa",
              "modelscope iic/speech_campplus_sv_en_voxceleb_16k", "VoxCeleb2 dev (5,994 speakers), English",
              "Apache-2.0 (ModelScope licence field)", VOXCELEB_TERMS, "allowed-with-review",
              "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
              "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"),
    Candidate("eres2net-vox-en", "ERes2Net (3D-Speaker)", "sherpa",
              "modelscope iic/speech_eres2net_sv_en_voxceleb_16k", "VoxCeleb2 dev, English",
              "Apache-2.0 (ModelScope licence field)", VOXCELEB_TERMS, "allowed-with-review",
              "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
              "c4947caf150b8502fdd75bbe4089b971ab1ec42e90ee3ba547faca2cde44d9ee"),
    Candidate("campplus-zh-en-adv", "CAM++ (3D-Speaker), Chinese+English", "sherpa",
              "modelscope iic/speech_campplus_sv_zh_en_16k-common_advanced",
              "'large-scale Chinese and English speaker datasets' (not named on the card)",
              "Apache-2.0 (ModelScope licence field)", "training datasets not disclosed - unverified",
              "allowed-with-review", "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
              "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"),
    Candidate("eres2netv2-zh-200k", "ERes2NetV2 (3D-Speaker)", "sherpa",
              "modelscope iic/speech_eres2netv2_sv_zh-cn_16k-common", "~200k Mandarin speakers (not named)",
              "Apache-2.0 (ModelScope licence field)", "training datasets not disclosed - unverified",
              "allowed-with-review", "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
              "eda0bf86422a9725a3523d5a1d3d75dedf340664e0ba65cfc1c7b2a78b6cf0b5"),
    Candidate("eres2net-large-3dspk", "ERes2Net-Large (3D-Speaker)", "sherpa",
              "modelscope iic/speech_eres2net_large_sv_zh-cn_3dspeaker_16k", "3D-Speaker dataset, Mandarin",
              "Apache-2.0 (ModelScope licence field)", "3D-Speaker dataset terms not verified", "allowed-with-review",
              "3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx",
              "5d2456a101e8d9e785027c8af5ece72ccdef0bd8c1946388cb4391a6b62b2a2a"),
    Candidate("wespeaker-r34-lm", "ResNet34-LM (WeSpeaker)", "sherpa", "wespeaker voxceleb_resnet34_LM",
              "VoxCeleb2 dev, English", "CC BY 4.0 (follows dataset licence per WeSpeaker docs)", VOXCELEB_TERMS,
              "allowed-with-review", "wespeaker_en_voxceleb_resnet34_LM.onnx",
              "e9848563da86f263117134dfd7ad63c92355b37de492b55e325400c9d9c39012"),
    Candidate("wespeaker-r221-lm", "ResNet221-LM (WeSpeaker)", "sherpa", "wespeaker voxceleb_resnet221_LM",
              "VoxCeleb2 dev, English", "CC BY 4.0 (follows dataset licence per WeSpeaker docs)", VOXCELEB_TERMS,
              "allowed-with-review", "wespeaker_en_voxceleb_resnet221_LM.onnx",
              "182f4ae144d70dfeb78064f6d507f8aada35c732a782631152a2626a4f20a60a"),
    Candidate("wespeaker-r293-lm", "ResNet293-LM (WeSpeaker)", "sherpa", "wespeaker voxceleb_resnet293_LM",
              "VoxCeleb2 dev, English", "CC BY 4.0 (follows dataset licence per WeSpeaker docs)", VOXCELEB_TERMS,
              "allowed-with-review", "wespeaker_en_voxceleb_resnet293_LM.onnx",
              "f65dbc820e534eef64ae12d1e289e20244d60e60f7f00d7b092092b1c458be2e"),
    Candidate("wespeaker-campplus-lm", "CAM++-LM (WeSpeaker)", "sherpa", "wespeaker voxceleb_CAM++_LM",
              "VoxCeleb2 dev, English", "CC BY 4.0 (follows dataset licence per WeSpeaker docs)", VOXCELEB_TERMS,
              "allowed-with-review", "wespeaker_en_voxceleb_CAM++_LM.onnx",
              "231fe146b6ee64ffc39042e9953a1640fa3bd28c043ff3fcf0ea619e3aacb7ae"),
    Candidate("titanet-large", "TitaNet-Large (NVIDIA NeMo)", "sherpa", "nvidia/speakerverification_en_titanet_large",
              "VoxCeleb1/2, Fisher, Switchboard, LibriSpeech, NIST SRE 2004-2010 (English)", "CC BY 4.0",
              "includes LDC corpora (Fisher, Switchboard, SRE) whose licences restrict use - legal review; also "
              "trained on LibriSpeech, so LibriSpeech results are optimistic", "restricted",
              "nemo_en_titanet_large.onnx", "d51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77"),
    Candidate("titanet-small", "TitaNet-Small (NVIDIA NeMo)", "sherpa", "nvidia/speakerverification_en_titanet_small",
              "same composite set as TitaNet-Large (card not readable: HTTP 401)", "CC BY 4.0 (per sherpa mirror)",
              "as TitaNet-Large; model card unreadable", "unverified",
              "nemo_en_titanet_small.onnx", "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e"),
    Candidate("redimnet2-b3-vox2", "ReDimNet2-B3 (Palabra.ai)", "redimnet2", "PalabraAI/redimnet2 b3-vox2-lm (v1.0.0)",
              "VoxCeleb2 dev, English", "MIT (repository licence; no separate weight licence)", VOXCELEB_TERMS,
              "allowed-with-review", options={"model_name": "b3", "train_type": "lm", "dataset": "vox2"}),
    Candidate("redimnet2-b6-vox2", "ReDimNet2-B6 (Palabra.ai)", "redimnet2", "PalabraAI/redimnet2 b6-vox2-lm (v1.0.0)",
              "VoxCeleb2 dev, English", "MIT (repository licence; no separate weight licence)", VOXCELEB_TERMS,
              "allowed-with-review", options={"model_name": "b6", "train_type": "lm", "dataset": "vox2"}),
    Candidate("ecapa-speechbrain", "ECAPA-TDNN (SpeechBrain)", "speechbrain", "speechbrain/spkrec-ecapa-voxceleb",
              "VoxCeleb1 + VoxCeleb2, English", "Apache-2.0 (model card)", VOXCELEB_TERMS, "allowed-with-review",
              options={"source": "speechbrain/spkrec-ecapa-voxceleb"}),
]

# Researched but not downloaded or evaluated, with the reason (licence first, as required).
EXCLUDED = {
    "ReDimNet2 b6 vb2+vox2 / b3,b6 vb2+vox2+cnc2": "trained on VoxBlink2 (CC BY-NC-SA 4.0; its page states models "
                                                   "trained on it allow no commercial application)",
    "Paytmlabs/Pi-indic-speaker-embed-v1": "MIT adapter, but needs microsoft/wavlm-large (weight licence stated as MIT "
                                           "in unilm and CC BY-SA 3.0 in UniSpeech; pretraining data incl. "
                                           "GigaSpeech) and an espnet warm-start of unstated licence - unverified",
}


def by_id(model_id: str) -> Candidate:
    for c in CANDIDATES:
        if c.id == model_id:
            return c
    raise KeyError(f"unknown candidate {model_id!r}; known: {', '.join(c.id for c in CANDIDATES)}")
