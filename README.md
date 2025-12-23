Setup Python environment (macOS / zsh)

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Upgrade pip and install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. (Optional) Kaggle API: place your `kaggle.json` in `~/.kaggle/` or follow Kaggle docs to configure credentials.

4. Run the script:

```bash
python dataset.py
```

5. Run the analysis tasks:

```bash
python main.py
```

This creates sample `login_attempts.csv` and `firewall_logs.csv` if they do not exist,
and saves charts as `failed_logins_bar.png` and `firewall_alerts_line.png`.
