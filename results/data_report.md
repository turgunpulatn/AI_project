# Data report

| Class | Files | Skipped | Groups | Raw audio (min) | After cleaning (min) | Windows (incl. aug) |
|---|---|---|---|---|---|---|
| human | 9647 | 0 | 4885 | 1711.8 | 1477.3 | 57776 |
| ai | 9526 | 3 | 2813 | 1430.0 | 1275.5 | 55438 |

## Per language (files)

| Language | Human | AI |
|---|---|---|
| en | 3852 | 3836 |
| ru | 2857 | 3228 |
| team | 74 | 52 |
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
| Neural TTS (online voice site, en / ru) | 42 |
| User-reported mistakes | 21 |
| AI played through a real speaker | 18 |
| Other AI | 6 |

Mean loudness before: -27.2 dBFS (std 10.4) -> after: -20.0 dBFS (std 0.2)
Silence removed: 388.8 min

![before/after](preprocessing_example.png)
