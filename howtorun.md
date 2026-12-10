## Prerequisites
1. Python 3.12+ virtual environment with required dependencies installed:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install torch transformers psutil numpy pandas matplotlib
   ```

2. Local Llama-3.2-1B-Instruct model files placed in ./llama-3.2-1b (as configured in common.py). A dummy placeholder folder with the same name is included in the (extracted) zip file for demonstration

## Execution Steps
Open two terminals in the project folder (denoted T1, T2)
T1: start server using "python edge_server.py"
T2: Once [EDGE] Listening on 127.0.0.1:5000... appears, start client using "python local_client.py"
After local_client.py finishes and edge_server.py exits cleanly, generate models & plots using "python fit_and_plot.py" in any of the terminals.
All generated outputs are placed in a folder called milestone1_results.



##M2
python evaluate_milestone2.py
Open two terminals:
T1: python -u edge_server.py
T2: python -u run_live_validation_m2.py
When done, run python plot_milestone2.py