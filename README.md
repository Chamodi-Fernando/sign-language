# ASL Sign Recognition

This repository contains two experiments for recognizing American Sign Language signs from webcam input.

## Project structure

- `main` branch: the successful experiment in `experiments/exp2`
- `exp1-archive` branch: the earlier prototype in `experiments/exp1` for reference

## Quick start

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the successful demo:
   ```bash
   python experiments/exp2/webcam_test.py
   ```
4. To inspect feature extraction output:
   ```bash
   python experiments/exp2/feature_extraction.py
   ```

## Notes

- The trained model weights are not included in the repository.
- Place the model file at `experiments/exp2/ASL2_model.pth` before running the demo.
- The earlier experiment remains available on the `exp1-archive` branch.
