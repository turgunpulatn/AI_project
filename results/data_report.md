# Data report

| Class | Files | Skipped | Groups | Raw audio (min) | After cleaning (min) | Windows (incl. aug) |
|---|---|---|---|---|---|---|
| human | 9805 | 0 | 4886 | 1752.5 | 1516.4 | 59963 |
| ai | 9562 | 3 | 2813 | 1435.7 | 1281.0 | 55933 |

## Per language (files)

| Language | Human | AI |
|---|---|---|
| en | 3852 | 3836 |
| ru | 2857 | 3228 |
| team | 232 | 88 |
| uz | 2864 | 2407 |

## AI files per attack type

| Attack | Files |
|---|---|
| Neural TTS (Microsoft) | 3225 |
| Neural TTS (Piper / VITS) | 1260 |
| Voice changer: pitch shift | 1034 |
| Voice cloning (XTTS-v2) | 873 |
| Voice changer: formant / gender | 853 |
| Vocoder resynthesis | 719 |
| Voice changer: speed+pitch | 553 |
| Neural TTS (Google) | 500 |
| Voice changer: robot | 359 |
| Classic TTS (Windows SAPI) | 60 |
| User-reported mistakes | 57 |
| Neural TTS (online voice site, en / ru) | 42 |
| AI played through a real speaker | 18 |
| Other AI | 6 |

Mean loudness before: -27.2 dBFS (std 10.4) -> after: -20.0 dBFS (std 0.2)
Silence removed: 390.8 min

![before/after](preprocessing_example.png)
