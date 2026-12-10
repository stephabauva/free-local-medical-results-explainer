# Free Local Medical Results Explainer

Upload French lab reports (PDF, screenshots, photos) and get a plain-language explanation of your results,
in **English or French** (switch at any time in the app).

![The app's home screen in English](docs/screenshot.png)

## Private by design

Medical results are among your most sensitive data. This app never lets them leave your Mac:

- **No cloud, no account, no API key.** The AI models run on your own computer through LM Studio.
- **Nothing sent to the internet.** The app only talks to `127.0.0.1` (your Mac). You can turn Wi-Fi off
  once the models are downloaded and it still works.
- **Nothing stored.** Uploads are kept in memory only, never written to disk, and are gone when you stop the app.
  File names are not even logged.
- **Text recognition on device** with Apple's built-in Vision framework.
- **Open source:** you can read every line of what runs.

> This tool helps you understand a report. It does not replace a doctor.

## Recommended hardware

| | Minimum | Recommended |
|---|---|---|
| Mac | Apple Silicon (M1 or later) | M1 Pro / M2 or later |
| Memory (RAM) | 16 GB | 24 GB or more |
| Free disk | 15 GB | 20 GB (SSD) |
| macOS | 14 Sonoma | latest |

Apple Silicon only (the reader model uses MLX, text recognition uses Apple Vision).
On 16 GB the app loads one model at a time.

## How long it takes

Measured on an M1 Pro with 16 GB (faster on newer Macs):

| Documents | Average time |
|---|---|
| 1 page | about 1 to 1.5 min |
| 2-page report | about 2 min |
| 7-page report | about 6 min |
| 9 pages (two reports together) | about 8 min |

Roughly 30 to 40 seconds per page, plus about 30 seconds to load the models. Follow-up chat answers take
a few seconds.

## Install

1. Install [LM Studio](https://lmstudio.ai) and open it once.
2. Install Xcode Command Line Tools if needed: `xcode-select --install`
3. Get the code and run the setup (downloads about 9 GB of models):
   ```bash
   git clone https://github.com/stephabauva/free-local-medical-results-explainer.git
   cd free-local-medical-results-explainer
   ./setup.command
   ```

## Use

- **Start:** double-click `start.command`. The app opens at http://127.0.0.1:8765
- **Stop:** double-click `stop.command` (also frees the models' memory).

Drop one or more documents, choose English or French, click **Explain**. You get:
values within or outside the lab's own ranges, the lab's advice that applies to you, test results to
discuss with your doctor, a combined conclusion, general lifestyle tips (never supplements), and a chat
to ask questions about your results.

## How it works

- Pages are rebuilt as printed rows (PDF text, or Apple's on-device OCR for scans and photos).
- **Qwen3-VL-8B** (MLX 4-bit) reads one page at a time.
- Plain code then checks every value: kept only if its label and value are on the same printed row;
  normal/high/low and serology cutoffs are compared with the lab's printed ranges by arithmetic.
- **MedGemma 1.5 4B** suggests a range only when the lab printed none; shown with "?" and never counted
  as abnormal.

Models and settings: `config.json`. Fictional test files: `samples/`.
