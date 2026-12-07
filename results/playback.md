# Playback (replay) detector

Data: 87 real replays recorded through a speaker into this laptop's mic (50 of them AI voices played from a phone/laptop into the app), 79 live microphone recordings, 2500 recordings with simulated phone / laptop-speaker replay. 5-fold CV grouped by source.

First three columns per 2 s window; the last three per REAL recording with the calibrated threshold (nested estimate). Mic accuracy = mean of live voices accepted and replays caught.

| Model | Acc (all windows) | EER (all) | EER (real windows) | **Mic accuracy** | Live voice accepted | Played from a device caught |
|---|---|---|---|---|---|---|
| P1 VoxCNN (own) on log-mel ✔ | 92.4% | 0.075 | 0.171 | **86.9%** | 86.8% | 87.0% |
| P2 WavLM features + own MLP | 89.6% | 0.104 | 0.197 | **81.1%** | 84.6% | 77.6% |

Selected: **P1 VoxCNN (own) on log-mel**. Mic accuracy 86.9%: at least 75%, so the detector is **enabled** in the app.

**Rule for microphone input in the app.** On live microphone audio the main voice model does not work (it learned clean digital fakes), so a recording made with the microphone is judged by this detector: "played from a device" when its score is at least **0.24** (calibrated on the real recordings). Nested estimate on 79 live and 87 replayed recordings: live voice accepted **86.8%**, played from a device caught **87.0%**.
