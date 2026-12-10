# Qwen4 on a Colab L4

Run Qwen4 on an NVIDIA L4 in your own Google Colab account and use it from Oh My Pi (OMP), T3 Code, or an OpenAI-compatible client on Windows. The launcher connects through your authenticated Colab notebook and serves the API on your computer at `http://127.0.0.1:18101/v1`. The ZIP contains the launcher, a CUDA patch, and the OMP profile template.

The launcher uses `UD-Q3_K_XL` weights. [Download the abliterated GGUF from SC117 on Hugging Face](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/tree/adc42b50ad912f36717a5c8836bd1922a18caac7/UD-Q3_K_XL).

## Stock vs. tuned llama.cpp

![Output tokens per second on a Colab L4. Unsloth goes from 54.6 stock to 106.5 tuned, and abliterated goes from 55.2 to 114.0.](l4-tuning/l4-speed-comparison.png)

Three verified coding runs per model and configuration on the same L4. Decode speed is total generated tokens divided by time spent generating. [Benchmark data and long-context results](l4-tuning/matched-l4-results.md)

**[Download the Windows ZIP](https://github.com/jokrasno/tools/releases/download/qwen4-colab-l4-v1.0.1/qwen4-colab-l4.zip)** · [Release and checksums](https://github.com/jokrasno/tools/releases/tag/qwen4-colab-l4-v1.0.1)

## Quick start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Oh My Pi](https://github.com/can1357/oh-my-pi#install), then open a new PowerShell window.
2. In [Google Colab](https://colab.research.google.com/), open a notebook, choose **Runtime → Change runtime type → L4 GPU**, and connect. Use a paid Colab plan with a positive Compute Unit balance and access to an L4. Keep one L4 connected while setting up. [Colab runtime restrictions](https://research.google.com/colaboratory/faq.html)
3. Extract the ZIP to a writable folder outside OneDrive. Open PowerShell in that folder and run the command below. If PowerShell blocks scripts from the downloaded ZIP, open the ZIP’s **Properties**, select **Unblock**, then extract it again. Complete Google sign-in with the account that owns the notebook if prompted.

   ```powershell
   .\Start-Qwen.ps1
   ```

The script fetches the pinned Colab CLI with uv, creates the dedicated `qwen4-colab` OMP profile, starts the relay, waits for the model, and opens chat. A fresh Colab VM downloads about 31 GB of weights and compiles the patched CUDA backend. The VM reuses those files for the rest of its lifetime. Existing OMP profiles can use [the provider template](qwen4-omp.example.yml).

If PowerShell reports that script execution is disabled, run `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned` from the extracted folder and retry the command in that session.

This setup was tested on Windows with OMP 18.0.1 and Colab CLI 0.8.1. The current Colab CLI lists Linux and macOS as its officially supported platforms. [Colab CLI platform support](https://github.com/googlecolab/google-colab-cli#readme)

## Use T3 Code or another client

Run `.\Start-Qwen.ps1 -AttachOnly` to start the relay and create the OMP profile without opening an interactive chat.

- **T3 Code:** Under **Settings → Providers**, add a **Local ACP command**. Set the executable to the path printed by `(Get-Command omp).Source`, the argument to `acp`, and the provider environment variable `OMP_PROFILE` to `qwen4-colab`. Select **Qwen4-35B-A3B Abliterated (Colab)** in chat.
- **Other clients:** Use `http://127.0.0.1:18101/v1` as the OpenAI base URL and `qwen4-35b-a3b-abliterated` as the model ID. The localhost relay uses your Colab authentication in the background. If the client requires an API key field, enter `local-only`.

The tuned chat preset uses a `Q4_0` attention cache, MTP depth five, and GPU sampling. The server and OMP use a 262,144-token context window with up to 8,192 tokens per reply. [Pinned launch settings](l4-tuning/best-config.json)

The launcher can use Windows OpenSSH if you set `QWEN4_COLAB_SSH_KEY` to the path of your SSH private key before starting it. Without an SSH key, the authenticated Colab notebook relay still serves the same local URL.

## Stop, reconnect, or troubleshoot

| Command | What it does |
| --- | --- |
| `.\Colab-Qwen.ps1 Stop` | Releases the L4 to stop spending Compute Units. |
| `.\Colab-Qwen.ps1 Status` | Checks the registered Colab runtime. |
| `.\Colab-Qwen.ps1 Reconnect` | Restores the localhost relay while the existing Colab model is still running. |
| `.\Start-Qwen.ps1 -StockCuda` | Starts the previous CUDA engine on a fresh L4 while keeping the tuned attention cache and drafter. |

If setup finds zero L4s, confirm the notebook is **Connected** and sign in to the CLI with the same Google account.

```powershell
uv run --no-project --python 3.13 --with google-colab-cli==0.8.1 colab --auth oauth2 sessions
```

To follow startup, run `!tail -n 30 /content/qwen4-l4/server.log` in a Colab cell. Keep the Colab notebook open while using the model. If the runtime expires, connect a new L4 and rerun `.\Start-Qwen.ps1`.

The CUDA patch builds on [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/9b2d8001a3c9a1451e5de7cc480833801b8f4b82) ([MIT notice](LICENSE-llama.cpp)). This project grew out of the [upstream Colab GLM toolkit](https://github.com/alesha-pro/tools/tree/main/colab-g4-glm53).
