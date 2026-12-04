# Playback (replay) detector

Data: 59 real replays recorded through a speaker into this laptop's mic (22 of them AI voices played from a phone/laptop into the app), 62 live microphone recordings, 2500 recordings with simulated phone / laptop-speaker replay. 5-fold CV grouped by source.

First three columns per 2 s window; the last three per REAL recording with the calibrated threshold (nested estimate). Mic accuracy = mean of live voices accepted and replays caught.

| Model | Acc (all windows) | EER (all) | EER (real windows) | **Mic accuracy** | Live voice accepted | Played from a device caught |
|---|---|---|---|---|---|---|
| P1 VoxCNN (own) on log-mel ✔ | 92.5% | 0.075 | 0.244 | **82.2%** | 82.6% | 81.9% |
| P2 WavLM features + own MLP | 89.7% | 0.104 | 0.249 | **75.8%** | 78.9% | 72.8% |

Selected: **P1 VoxCNN (own) on log-mel**. Mic accuracy 82.2%: at least 75%, so the detector is **enabled** in the app.

**Rule for microphone input in the app.** On live microphone audio the main voice model does not work (it learned clean digital fakes), so a recording made with the microphone is judged by this detector: "played from a device" when its score is at least **0.26** (calibrated on the real recordings). Nested estimate on 62 live and 59 replayed recordings: live voice accepted **82.6%**, played from a device caught **81.9%**.
