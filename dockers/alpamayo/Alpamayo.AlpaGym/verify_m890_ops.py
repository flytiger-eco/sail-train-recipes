"""Run inside the M890 PPISP image with one assigned device."""
import torch
import lietorch
import torch_scatter
import ppisp


def verify():
    x = torch.tensor([[0.125, -0.25, 0.5, 0.1, 0.2, -0.3]], device="cuda", requires_grad=True)
    y = lietorch.SE3.exp(x).log()
    y.square().sum().backward()
    torch.testing.assert_close(y, x, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x.grad, 2*x, atol=1e-5, rtol=1e-5)
    print("SE3 max errors", (x-y).abs().max().item(), (x.grad-2*x).abs().max().item())

    values = torch.tensor([1., 3., -1., 5., 9.], device="cuda", requires_grad=True)
    offsets = torch.tensor([0, 2, 5], dtype=torch.long, device="cuda")
    minimum, _ = torch_scatter.segment_min_csr(values, offsets)
    maximum, _ = torch_scatter.segment_max_csr(values, offsets)
    torch.testing.assert_close(minimum, values.new_tensor([1., -1.]))
    torch.testing.assert_close(maximum, values.new_tensor([3., 9.]))
    (minimum + maximum).sum().backward()
    torch.testing.assert_close(values.grad, values.new_tensor([1., 1., 1., 0., 1.]))
    print("CSR min/max and gradients passed")

    isp = ppisp.PPISP(1, 1, ppisp.PPISPConfig(use_controller=False)).cuda()
    rgb = torch.linspace(.05, .95, 3*32*32).view(32, 32, 3).cuda().requires_grad_()
    image = isp(rgb, camera_idx=0, frame_idx=0)
    image.mean().backward()
    if not (torch.isfinite(image).all() and torch.isfinite(rgb.grad).all() and rgb.grad.abs().max()>0):
        raise RuntimeError("Invalid PPISP response or gradient")
    print("PPISP mean and gradient norm", image.mean().item(), rgb.grad.norm().item())


if __name__ == "__main__":
    verify()
