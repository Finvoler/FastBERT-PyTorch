import torch
import bert_gemm
from transformers import BertModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@torch.no_grad()
def test_3d_input_precision():
    """测试 3D 输入的精度"""
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    dense1 = layer.intermediate.dense
    
    # 3D 输入
    x = torch.randn(8, 128, dense1.in_features, device="cuda", dtype=torch.float16)
    
    # PyTorch 原生
    out_pytorch = dense1(x)
    
    # 手动计算（3D -> 2D）
    orig_shape = x.shape
    x_2d = x.view(-1, orig_shape[-1])
    
    w = dense1.weight.t().contiguous()
    b = dense1.bias
    
    # bert_gemm (2D)
    out_2d = bert_gemm.bert_gemm_forward(x_2d, w, b, False, False)
    out_2d = torch.nn.functional.gelu(out_2d)
    
    # 恢复 3D
    out_manual = out_2d.view(orig_shape[0], orig_shape[1], out_2d.shape[-1])
    
    # 对比
    diff = (out_pytorch - out_manual).abs()
    print(f"[3D Input Test]")
    print(f"  Input shape: {x.shape}")
    print(f"  Reshaped to: {x_2d.shape}")
    print(f"  GEMM output: {out_2d.shape}")
    print(f"  Final shape: {out_manual.shape}")
    print(f"  PyTorch range: [{out_pytorch.min():.4f}, {out_pytorch.max():.4f}]")
    print(f"  Manual range: [{out_manual.min():.4f}, {out_manual.max():.4f}]")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")

@torch.no_grad()
def test_custom_layer_3d():
    """测试自定义层处理 3D 输入"""
    from src.custom_bert.layers.custom_layer import BertIntermediateWMMAGelu
    
    model = BertModel.from_pretrained("ckpts/bert-base-uncased").cuda().half()
    layer = model.encoder.layer[0]
    
    x = torch.randn(8, 128, layer.intermediate.dense.in_features, device="cuda", dtype=torch.float16)
    
    # PyTorch 原生
    out_pytorch = layer.intermediate.dense(x)
    
    # 自定义层
    custom_layer = BertIntermediateWMMAGelu(layer.intermediate.dense)
    out_custom = custom_layer(x)
    
    # 对比
    diff = (out_pytorch - out_custom).abs()
    print(f"\n[Custom Layer 3D]")
    print(f"  Input shape: {x.shape}")
    print(f"  PyTorch output: {out_pytorch.shape}")
    print(f"  Custom output: {out_custom.shape}")
    print(f"  PyTorch range: [{out_pytorch.min():.4f}, {out_pytorch.max():.4f}]")
    print(f"  Custom range: [{out_custom.min():.4f}, {out_custom.max():.4f}]")
    print(f"  Max error: {diff.max().item():.6f}")
    print(f"  Mean error: {diff.mean().item():.6f}")

if __name__ == "__main__":
    print("=" * 60)
    print("3D Input Precision Test")
    print("=" * 60)
    
    print("\n[1] Testing manual 3D processing...")
    test_3d_input_precision()
    
    print("\n[2] Testing custom layer with 3D input...")
    test_custom_layer_3d()
    
    print("\n" + "=" * 60)
