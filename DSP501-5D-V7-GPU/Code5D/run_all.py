"""Chạy toàn bộ: python run_all.py   (hoặc chạy từng bước theo README)."""
import figures, prepare_data, pilot, train, tune, evaluate, rq5
import config as C
C.FIG.mkdir(exist_ok=True)
figures.block_diagram(); figures.butterworth_response()
prepare_data.main()
pilot.main()
train.main()
tune.main()
evaluate.main()
rq5.main()
