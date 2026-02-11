#!/bin/bash
pip install -r requirements.txt
python train.py
streamlit run app.py
