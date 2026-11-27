from pathlib import Path
import torch
from src.model import ECGArrhythmiaTransformer


def export_to_onnx(output_path: Path = Path("artifacts/ecg_transformer.onnx")) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = ECGArrhythmiaTransformer()
    model.eval()

    dummy_input = torch.randn(1, 12, 5000)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["ecg_signal"],
        output_names=["arrhythmia_logits"],
        dynamic_axes={"ecg_signal": {0: "batch_size"}, "arrhythmia_logits": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"Model successfully exported to {output_path}")


if __name__ == "__main__":
    export_to_onnx()
