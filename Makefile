.PHONY: install test benchmark train-iris evaluate-iris compress-image evaluate-image clean

PYTHON = python3
PIP = pip3

install:
	$(PIP) install -r requirements.txt

test:
	pytest tests/

benchmark:
	$(PYTHON) benchmark.py --num_samples 10000 -k 8 --max_iter 5

train-iris:
	$(PYTHON) train.py --task iris -k 3 --device cpu

evaluate-iris:
	$(PYTHON) evaluate.py --task iris --checkpoint outputs/iris_kmeans_centroids.pt

compress-image:
	mkdir -p images
	@for k in 2 4 8 16 32 64 128; do \
		echo "Compressing image with K=$$k..."; \
		$(PYTHON) train.py --task image -k $$k --output_dir images; \
	done

evaluate-image:
	@for k in 2 4 8 16 32 64 128; do \
		echo "Evaluating compressed image K=$$k..."; \
		$(PYTHON) evaluate.py --task image --checkpoint images/image_kmeans_K$$k.pt; \
	done

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache outputs/
