"""Build the INT8 inference model once during deployment, outside the web worker."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "runtime_model"
REPO = "sithum8363/new_classifiaction_bert"
REVISION = "d9fb5446bd520f5231758dff3f8d4ee4ff1e64c3"


def export(out):
    import torch
    from transformers import AutoTokenizer, BertForSequenceClassification

    source = os.environ.get("LOCAL_BERT_PATH", REPO)
    options = {} if source != REPO else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **options)
    model, info = BertForSequenceClassification.from_pretrained(
        source, attn_implementation="eager", use_safetensors=True,
        output_loading_info=True, **options
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or model.config.num_labels != 6:
        raise ValueError("Expected the complete six-class Hiru News checkpoint.")
    model.eval()
    tokenizer.backend_tokenizer.save(str(DEST / "tokenizer.json"))
    inputs = tokenizer("Rain expected in Kandy", return_tensors="pt")

    class Classifier(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, ids, mask):
            return self.net(input_ids=ids, attention_mask=mask).logits

    with torch.no_grad():
        torch.onnx.export(
            Classifier(model).eval(),
            (inputs["input_ids"], inputs["attention_mask"]), str(out),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "length"},
                          "attention_mask": {0: "batch", 1: "length"},
                          "logits": {0: "batch"}},
            opset_version=17, dynamo=False,
        )


def quantize(path):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(path), str(DEST / "news.onnx"),
                     op_types_to_quantize=["MatMul", "Gather", "Gemm"],
                     weight_type=QuantType.QUInt8, per_channel=True,
                     extra_options={"MatMulConstBOnly": True})


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    if len(sys.argv) == 3:
        {"export": export, "quantize": quantize}[sys.argv[1]](Path(sys.argv[2]))
    else:
        with TemporaryDirectory() as work:
            path = str(Path(work) / "base.onnx")
            for step in ("export", "quantize"):
                print(f"Starting {step}", flush=True)
                subprocess.run([sys.executable, __file__, step, path], check=True)
        print(f"INT8 model size {(DEST/'news.onnx').stat().st_size/1e6:.1f} MB")
