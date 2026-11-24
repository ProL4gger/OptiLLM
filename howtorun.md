Open two terminals
T1: start server using "python edge_server.py"
T2: Once [EDGE] Listening on 127.0.0.1:5000... appears, start client using "python local_client.py"
    After local_client.py finishes and edge_server.py exits cleanly, generate models & plots using "python fit_and_plot.py"