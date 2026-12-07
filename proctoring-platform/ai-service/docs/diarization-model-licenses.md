# Diarization model licences

The AI service uses these pretrained components for its custom pyannote 3.1
speaker-diarization pipeline:

| Component | Repository | Declared licence | Role |
|---|---|---|---|
| Pipeline implementation | [pyannote.audio](https://github.com/pyannote/pyannote-audio) | MIT | Speaker diarization pipeline code |
| Segmentation weights | [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) | MIT | Speaker activity and overlap segmentation |
| Speaker embedding weights | [hbredin/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/hbredin/wespeaker-voxceleb-resnet34-LM) | Apache-2.0 | Speaker embeddings used for clustering |

Do not replace the embedding entry with
`pyannote/wespeaker-voxceleb-resnet34-LM`: that repository declares CC-BY-4.0
and does not meet this project's MIT/Apache-only requirement.

The pyannote repositories are gated: accept their access conditions and configure
`HF_TOKEN` before the first download. Access gating is separate from the licence.

This records the upstream repository declarations for the selected components;
it is not legal advice. Re-check exact model repository licences and downloaded
artifacts before distributing a production build.
