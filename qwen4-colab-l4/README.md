# Qwen4 on a Colab L4

Run Qwen4 on an NVIDIA L4 in your own Google Colab account and use it from Oh My Pi (OMP), T3 Code, or an OpenAI-compatible client on Windows. The launcher connects through your authenticated Colab notebook and serves the API on your computer at `http://127.0.0.1:18101/v1`. The ZIP contains the launcher, a CUDA patch, and the OMP profile template.

**[Download the Windows ZIP](https://github.com/jokrasno/tools/releases/download/qwen4-colab-l4-v1.0.0/qwen4-colab-l4.zip)** · [Release and checksums](https://github.com/jokrasno/tools/releases/tag/qwen4-colab-l4-v1.0.0)

## Live OMP agent benchmark

**67.6 generated tokens/sec** averaged across three model calls from one OMP job. The L4 generated **8,424 tokens in 124.60 seconds of decoding**, and evaluated **57,867 prompt tokens in 86.35 seconds**. The observed server window was about **3 min 35 sec**, or **39.1 generated tokens/sec** including prompt processing and gaps between calls. Including just model prefill and decoding, the rate was **39.9 tokens/sec**. The final slot had **58,728 tokens** in context.

| Call | Prompt tokens processed | Prefill seconds | Prefill tok/s | Generated tokens | Decode seconds | Decode tok/s | Draft tokens accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 50,213 | 78.83 | 636.9 | 7,558 | 111.62 | 67.7 | 5,471 of 10,430 |
| 2 | 7,615 | 7.30 | 1,043.4 | 120 | 1.76 | 67.6 | 89 of 155 |
| 3 | 39 | 0.22 | 176.1 | 746 | 11.22 | 66.4 | 538 of 1,035 |

Overall prompt processing averaged **670.1 tok/s**. The drafter accepted **6,098 of 11,620 proposals (52.5%)**. Decode TPS divides the generated token intervals by decode time, matching llama.cpp's reported rate. The measurement uses timing and token counts only. [Timing data](https://github.com/jokrasno/tools/blob/main/qwen4-colab-l4/l4-tuning/agent-job-benchmark.json)

## Base llama.cpp comparison

| Fixed test | Base or stock llama.cpp | Patched L4 profile |
| --- | ---: | ---: |
| ~5K input, median of six prompts per run | 49.0 to 55.9 tok/s, stock b13065 with Q8 cache and drafting off | 99.6 to 100.1 tok/s with the full tuned profile |
| ~5K input, same b13077 engine and settings | 98.4 to 100.3 tok/s, patch off | 99.6 to 100.1 tok/s, patch on |
| 64,892 input tokens, 25-token retrieval reply | 104.4 to 109.0 tok/s, patch off | 123.9 to 124.5 tok/s, patch on |
| 130,891 input tokens, 25-token retrieval reply | 69.9 tok/s, earlier tuned stock b13065 | 113.7 tok/s |
| 249,885 input tokens, 29-token retrieval reply | 40.2 tok/s, earlier tuned stock b13065 | 74.3 tok/s |

The 65K test isolates the patch using the same b13077 binary, model, and settings. The repeat was **14% faster** than the faster patch-off run. Prompt processing on those four runs ranged from 1,159 to 1,172 tok/s. The two largest retrieval tests used the same prompts across engine versions. Patched prefill took 121.5 seconds at 131K and 263.6 seconds near 250K, and both tests recovered all three codes. The stock comparisons used fixed test prompts. The live OMP job was measured once on the patched setup.

## Quick start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Oh My Pi](https://github.com/can1357/oh-my-pi#install), then open a new PowerShell window.
2. In [Google Colab](https://colab.research.google.com/), open a notebook, choose **Runtime → Change runtime type → L4 GPU**, and connect. Use a paid Colab plan with a positive Compute Unit balance and access to an L4. Keep one L4 connected while setting up. [Colab runtime restrictions](https://research.google.com/colaboratory/faq.html)
3. Extract the ZIP to a writable folder outside OneDrive. Open PowerShell in that folder and run the command below. If PowerShell blocks scripts from the downloaded ZIP, open the ZIP’s **Properties**, select **Unblock**, then extract it again. Complete Google sign-in with the account that owns the notebook if prompted.

   ```powershell
   .\Start-Qwen.ps1
   ```

The script fetches the pinned Colab CLI with uv, creates the dedicated `qwen4-colab` OMP profile, starts the relay, waits for the model, and opens chat. A fresh Colab VM downloads about 31 GB of weights and compiles the patched CUDA backend. The VM reuses those files for the rest of its lifetime. Existing OMP profiles can use [the provider template](qwen4-omp.example.yml).

If PowerShell reports that script execution is disabled, run `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned` from the extracted folder and retry the command in that session.

This setup was tested on Windows with OMP 18.0.1 and Colab CLI 0.8.0. The current Colab CLI lists Linux and macOS as its officially supported platforms. [Colab CLI platform support](https://github.com/googlecolab/google-colab-cli#readme)

## Use T3 Code or another client

Run `.\Start-Qwen.ps1 -AttachOnly` to start the relay and create the OMP profile without opening an interactive chat.

- **T3 Code:** Under **Settings → Providers**, add a **Local ACP command**. Set the executable to the path printed by `(Get-Command omp).Source`, the argument to `acp`, and the provider environment variable `OMP_PROFILE` to `qwen4-colab`. Select **Qwen4-35B-A3B Abliterated (Colab)** in chat.
- **Other clients:** Use `http://127.0.0.1:18101/v1` as the OpenAI base URL and `qwen4-35b-a3b-abliterated` as the model ID. The localhost relay uses your Colab authentication in the background. If the client requires an API key field, enter `local-only`.

The tuned model uses the pinned `UD-Q3_K_XL` weights, four-bit attention cache, MTP depth five, and GPU sampling. The server and OMP use a 262,144-token context window with up to 8,192 tokens per reply. [Pinned settings](l4-tuning/best-config.json)

## Stop, reconnect, or troubleshoot

| Command | What it does |
| --- | --- |
| `.\Colab-Qwen.ps1 Stop` | Releases the L4 to stop spending Compute Units. |
| `.\Colab-Qwen.ps1 Status` | Checks the registered Colab runtime. |
| `.\Colab-Qwen.ps1 Reconnect` | Restores the localhost relay while the existing Colab model is still running. |
| `.\Start-Qwen.ps1 -StockCuda` | Starts the previous CUDA engine on a fresh L4 while keeping the tuned attention cache and drafter. |

If setup finds zero L4s, confirm the notebook is **Connected** and sign in to the CLI with the same Google account.

```powershell
uv run --no-project --python 3.13 --with google-colab-cli==0.8.0 colab --auth oauth2 sessions
```

To follow startup, run `!tail -n 30 /content/qwen4-l4/server.log` in a Colab cell. Keep the Colab notebook open while using the model. If the runtime expires, connect a new L4 and rerun `.\Start-Qwen.ps1`.

The CUDA patch builds on [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/9b2d8001a3c9a1451e5de7cc480833801b8f4b82) ([MIT notice](LICENSE-llama.cpp)). Colab downloads the pinned weights from [SC117 on Hugging Face](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF). This project grew out of the [upstream Colab GLM toolkit](https://github.com/alesha-pro/tools/tree/main/colab-g4-glm53).
