# TB-Screen AI v1.0 integration patch
Apply only to the existing project, not as a new repository. Back up the files listed below before copying. No data, checkpoints, or research outputs are included or overwritten.

Files: backend/main.py, dashboard/app.py, tests/test_frozen_api.py, reports/model_card.md, reports/experiment_report.md, compose.yaml, Dockerfile, requirements.txt.

Install requirements; run pytest. Start `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` and in a second terminal `python -m streamlit run dashboard/app.py --server.address 127.0.0.1`.

The API requires checkpoints/resnet18.pt and results/final_evaluation/experiment_lock.json; it verifies the checkpoint hash and uses the exact frozen threshold from that lock. Grad-CAM requires the existing src/research_analysis.py. Use only public de-identified research images. Do not deploy as a clinical service. Tests used a synthetic checkpoint and image; real local integration, Streamlit rendering and Docker are not verified here.
