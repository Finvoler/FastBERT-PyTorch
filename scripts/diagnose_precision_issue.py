import torch
import sys
sys.path.insert(0, '/home/stutorche/bert/submodule/bert_gemm')
import bert_gemm_a100_debug

@torch.no_grad()
def diagnose_precision():
    """诊断 A100 kernel 的精度问题"""
    
    print("=" * 70)
    print("A100 Kernel 精度问题诊断")
    print("=" * 70)
    
    # =======================================================
    # 测试 1: 验证共享内存加载
    # =======================================================
    print("\n【测试 1】验证共享内存加载")
    print("-" * 70)
    
    M, K, N = 64, 32, 64
    print(f"矩阵大小: M={M}, K={K}, N={N}")
    
    A = torch.randn(M, K, device='cuda', dtype=torch.float16).contiguous()
    B = torch.randn(K, N, device='cuda', dtype=torch.float16).contiguous()
    
    # 导出共享内存内容
    debug_result = bert_gemm_a100_debug.debug_shared_memory_load(A, B, M, N, K)
    s_a_debug = debug_result[0].view(16, 16).float()
    s_b_debug = debug_result[1].view(16, 16).float()
    
    print("\n共享内存 s_a[16x16] 前 4x4:")
    print(s_a_debug[:4, :4])
    print(f"\n共享内存 s_a 范围: [{s_a_debug.min():.4f}, {s_a_debug.max():.4f}]")
    
    print("\n共享内存 s_b[16x16] 前 4x4:")
    print(s_b_debug[:4, :4])
    print(f"\n共享内存 s_b 范围: [{s_b_debug.min():.4f}, {s_b_debug.max():.4f}]")
    
    # 验证共享内存是否正确加载
    A_expected = A[:16, :16].float()
    B_expected = B[:16, :16].float()
    
    # 注意：s_a 是 [K, M] 存储的，而 A 是 [M, K]
    # s_a[k][m] = A[m * K + k]
    s_a_reconstructed = torch.zeros(16, 16, device='cuda')
    for m in range(16):
        for k in range(16):
            s_a_reconstructed[k, m] = A[m, k]
    
    diff_a = (s_a_debug - s_a_reconstructed).abs()
    print(f"\ns_a 加载误差: Max = {diff_a.max():.6f}, Mean = {diff_a.mean():.6f}")
    
    if diff_a.max() < 0.01:
        print("✅ 共享内存加载正确")
    else:
        print("❌ 共享内存加载错误！")
        print(f"   最大误差位置: ({diff_a.argmax(dim=0)[0].item()}, {diff_a.argmax(dim=1)[0].item()})")
    
    # =======================================================
    # 测试 2: 验证单个 WMMA 操作
    # =======================================================
    print("\n\n【测试 2】验证单个 WMMA 操作")
    print("-" * 70)
    
    # 执行单个 WMMA
    wmma_result = bert_gemm_a100_debug.debug_single_wmma(A, B, M, N, K)
    print(f"WMMA 结果形状: {wmma_result.shape}")
    print(f"\nWMMA 结果前 4x4:")
    print(wmma_result[:4, :4].float())
    print(f"\nWMMA 结果范围: [{wmma_result.min():.4f}, {wmma_result.max():.4f}]")
    
    # 计算 PyTorch 参考结果（只计算第一个 16x16 块）
    ref_result = torch.matmul(A[:16, :16], B[:16, :16]).float()
    print(f"\nPyTorch 参考结果前 4x4:")
    print(ref_result[:4, :4])
    print(f"\nPyTorch 参考结果范围: [{ref_result.min():.4f}, {ref_result.max():.4f}]")
    
    # 对比结果
    diff = (wmma_result.float() - ref_result).abs()
    print(f"\nWMMA vs PyTorch 误差: Max = {diff.max():.6f}, Mean = {diff.mean():.6f}")
    
    if diff.max() < 0.1:
        print("✅ WMMA 计算正确")
    else:
        print("❌ WMMA 计算错误！")
        print(f"   最大误差位置: ({diff.argmax(dim=0)[0].item()}, {diff.argmax(dim=1)[0].item()})")
        
        # 详细对比第一个元素
        print(f"\n   详细对比第一个元素:")
        print(f"   A[0,0:4]: {A[0, :4].float()}")
        print(f"   B[0:4,0]: {B[:4, 0].float()}")
        print(f"   手动计算: {(A[0, :16].float() * B[:16, 0].float()).sum():.6f}")
        print(f"   WMMA 结果: {wmma_result[0, 0].float():.6f}")
        print(f"   PyTorch 结果: {ref_result[0, 0]:.6f}")
    
    # =======================================================
    # 测试 3: 与原始 A100 kernel 对比
    # =======================================================
    print("\n\n【测试 3】与原始 A100 kernel 对比")
    print("-" * 70)
    
    try:
        import bert_gemm_a100
        
        # 原始 A100 kernel
        orig_a100 = bert_gemm_a100.bert_gemm_forward_a100(
            A, B, None, use_gelu=False, output_fp32=False
        )
        
        # 转换为 float 进行对比
        orig_a100_f = orig_a100.float()
        wmma_result_f = wmma_result.float()
        
        # 对比前 16x16
        diff_a100 = (orig_a100_f[:16, :16] - wmma_result_f).abs()
        print(f"A100 Kernel vs Debug WMMA 误差: Max = {diff_a100.max():.6f}, Mean = {diff_a100.mean():.6f}")
        
        if diff_a100.max() < 0.1:
            print("✅ Debug WMMA 与原始 A100 一致")
        else:
            print("❌ Debug WMMA 与原始 A100 不一致")
            
    except ImportError:
        print("⚠️  无法导入 bert_gemm_a100，跳过对比")
    
    # =======================================================
    # 测试 4: 与原始 bert_gemm 对比
    # =======================================================
    print("\n\n【测试 4】与原始 bert_gemm 对比")
    print("-" * 70)
    
    try:
        import bert_gemm
        
        # 原始 bert_gemm
        orig_result = bert_gemm.bert_gemm_forward(
            A, B, None, use_gelu=False, output_fp32=False
        )
        
        orig_result_f = orig_result.float()
        wmma_result_f = wmma_result.float()
        
        # 对比前 16x16
        diff_orig = (orig_result_f[:16, :16] - wmma_result_f).abs()
        print(f"原始 bert_gemm vs Debug WMMA 误差: Max = {diff_orig.max():.6f}, Mean = {diff_orig.mean():.6f}")
        
        if diff_orig.max() < 0.1:
            print("✅ Debug WMMA 与原始 bert_gemm 一致")
        else:
            print("❌ Debug WMMA 与原始 bert_gemm 不一致")
            print(f"   原始结果 [0,0]: {orig_result_f[0, 0]:.6f}")
            print(f"   WMMA 结果 [0,0]: {wmma_result_f[0, 0]:.6f}")
            
    except ImportError:
        print("⚠️  无法导入 bert_gemm，跳过对比")
    
    # =======================================================
    # 测试 5: 大矩阵测试
    # =======================================================
    print("\n\n【测试 5】大矩阵测试")
    print("-" * 70)
    
    M_large, K_large, N_large = 64, 768, 3072
    print(f"矩阵大小: M={M_large}, K={K_large}, N={N_large}")
    
    A_large = torch.randn(M_large, K_large, device='cuda', dtype=torch.float16).contiguous()
    B_large = torch.randn(K_large, N_large, device='cuda', dtype=torch.float16).contiguous()
    
    # PyTorch 参考
    ref_large = torch.nn.functional.linear(A_large, B_large)
    
    # 原始 bert_gemm
    try:
        import bert_gemm
        orig_large = bert_gemm.bert_gemm_forward(
            A_large, B_large, None, use_gelu=False, output_fp32=False
        )
        
        diff_large = (ref_large - orig_large).abs()
        print(f"\n原始 bert_gemm vs PyTorch: Max = {diff_large.max():.6f}, Mean = {diff_large.mean():.6f}")
        
    except ImportError:
        print("⚠️  无法导入 bert_gemm，跳过测试")
    
    # A100 kernel
    try:
        import bert_gemm_a100
        a100_large = bert_gemm_a100.bert_gemm_forward_a100(
            A_large, B_large, None, use_gelu=False, output_fp32=False
        )
        
        diff_a100_large = (ref_large - a100_large).abs()
        print(f"A100 kernel vs PyTorch: Max = {diff_a100_large.max():.6f}, Mean = {diff_a100_large.mean():.6f}")
        
    except ImportError:
        print("⚠️  无法导入 bert_gemm_a100，跳过测试")
    
    # =======================================================
    # 总结
    # =======================================================
    print("\n\n" + "=" * 70)
    print("诊断总结")
    print("=" * 70)
    print("""
诊断结果分析：
1. 共享内存加载：查看是否有加载错误
2. WMMA 单步计算：查看计算本身是否正确
3. 与原始 A100 对比：查看是否是多次累加的问题
4. 与原始 bert_gemm 对比：查看是否是 tile 布局的问题
5. 大矩阵测试：查看是否是 K 循环的问题

根据以上测试结果，可以定位精度问题的具体来源：
- 如果共享内存加载错误 → 检查加载逻辑
- 如果 WMMA 单步错误 → 检查 WMMA 用法
- 如果单步正确但大矩阵错误 → 检查 K 循环累加
- 如果与原始版本不一致 → 检查 tile 布局或 stride
    """)

if __name__ == '__main__':
    diagnose_precision()
