"""U-Net plumbing: patches, masks, augmentation, and whole-tile prediction windows must line up exactly."""
import numpy as np
import pytest
import torch

from src.cnn import HALF, PatchSampler, UNet, masked_mse, predict_tiles, tile_windows
from tests.conftest import needs_data

DEV = torch.device("cpu")


def _grids(h=100, w=90, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2, h, w)).astype("float32")
    target = rng.normal(size=(h, w)).astype("float32")
    role = rng.integers(-1, 4, size=(h, w)).astype("int8")
    return x, target, role


def test_patch_centre_and_mask():
    x, target, role = _grids()
    s = PatchSampler(x, target, role, DEV)
    rows, cols = np.array([0, 50, 99]), np.array([0, 45, 89])  # corners and centre
    xb, tb, mb = s.batch(rows, cols, which=0)
    assert xb.shape == (3, 2, 64, 64)
    for i, (r, c) in enumerate(zip(rows, cols)):
        # the cell sits at index HALF of its patch
        assert xb[i, :, HALF, HALF].numpy() == pytest.approx(x[:, r, c])
        assert tb[i, HALF, HALF].item() == pytest.approx(target[r, c])
        assert mb[i, HALF, HALF].item() == float(role[r, c] == 0)
    # an interior patch equals the plain slice of the grids
    r, c = 50, 45
    sl = (slice(r - HALF, r + HALF), slice(c - HALF, c + HALF))
    assert np.array_equal(xb[1].numpy(), x[:, sl[0], sl[1]])
    assert np.array_equal(mb[1].numpy(), (role[sl] == 0).astype("float32"))


def test_mask_never_covers_padding():
    x, target, role = _grids()
    role[:] = 0  # every real cell is train
    s = PatchSampler(x, target, role, DEV)
    _, _, m = s.batch(np.array([0]), np.array([0]), which=0)
    # top-left patch: only the lower-right quadrant is inside the grid
    assert m[0].sum().item() == HALF * HALF


def test_augmentation_keeps_inputs_targets_masks_aligned():
    x, _, role = _grids()
    target = x[0].copy()  # target == input channel 0, so any misalignment shows up
    s = PatchSampler(x, target, role, DEV)
    torch.manual_seed(0)
    # patches fully inside the grid (outside it, inputs are reflect-padded and targets zero-padded;
    # those cells have mask 0, see test_mask_never_covers_padding)
    for _ in range(20):
        xb, tb, mb = s.batch(np.array([50, 60]), np.array([45, 40]), which=0, augment=True)
        assert torch.equal(xb[:, 0], tb)


def test_masked_mse_ignores_unmasked_cells():
    p = torch.zeros(1, 4, 4)
    t = torch.ones(1, 4, 4)
    m = torch.zeros(1, 4, 4)
    m[0, 0, 0] = 1
    t2 = t.clone()
    t2[0, 1:, :] = 1e6  # huge errors outside the mask
    assert masked_mse(p, t, m).item() == pytest.approx(1.0)
    assert masked_mse(p, t2, m).item() == pytest.approx(1.0)


class Channel0(torch.nn.Module):
    def forward(self, x):
        return x[:, 0]


@pytest.mark.parametrize("window", [(0, 37, 0, 41), (10, 50, 20, 70), (63, 100, 49, 90), (0, 100, 0, 90)])
def test_predict_tiles_windows_are_exact(window):
    """With an identity network, the prediction inside each window must equal the input there,
    including windows that touch the grid edges (padding) and odd sizes (multiple-of-8 rounding)."""
    x, _, _ = _grids()
    out = predict_tiles(Channel0(), x, [window], DEV)
    r0, r1, c0, c1 = window
    assert np.array_equal(out[r0:r1, c0:c1], x[0, r0:r1, c0:c1])
    outside = np.ones(out.shape, bool)
    outside[r0:r1, c0:c1] = False
    assert np.isnan(out[outside]).all()


def test_unet_shapes():
    m = UNet(cin=7)
    assert m(torch.zeros(2, 7, 64, 64)).shape == (2, 64, 64)
    assert m(torch.zeros(1, 7, 136, 200)).shape == (1, 136, 200)


@needs_data
@pytest.mark.parametrize("seed", [0, 5])
def test_tile_windows_cover_every_test_cell(seed, labels):
    from src.split import ROLE_TEST, load_roles, read_tiles
    depth, _, t = labels
    role = load_roles(seed)
    tiles = [(int(x["lon_min"]), int(x["lat_min"])) for x in read_tiles() if x[f"seed{seed}"] == "test"]
    covered = np.zeros(depth.shape, bool)
    for r0, r1, c0, c1 in tile_windows(t, depth.shape, tiles):
        covered[r0:r1, c0:c1] = True
    assert covered[role == ROLE_TEST].all()


def test_pointwise_sees_only_its_own_cell():
    """E25's control model: changing a neighbour must not change a cell's prediction (U-Net: it must)."""
    from src.cnn import PointwiseMLP, n_params
    torch.manual_seed(0)
    x = torch.randn(1, 7, 16, 16)
    x2 = x.clone()
    x2[0, :, 8, 9] += 5.0  # change one neighbour of cell (8, 8)
    for arch, should_change in [(PointwiseMLP(cin=7).eval(), False), (UNet(cin=7).eval(), True)]:
        with torch.no_grad():
            a, b = arch(x)[0, 8, 8].item(), arch(x2)[0, 8, 8].item()
        assert (abs(a - b) > 1e-6) == should_change
    assert n_params(PointwiseMLP(cin=7)) < n_params(UNet(cin=7)) / 10


def test_convstack_receptive_field():
    """E37's models: a cell sees exactly the (2 * n3 + 1)^2 window around it."""
    from src.cnn import ConvStack
    torch.manual_seed(0)
    for n3 in (1, 3):
        net = ConvStack(cin=7, n3=n3).eval()
        x = torch.randn(1, 7, 24, 24)
        with torch.no_grad():
            base = net(x)[0, 12, 12].item()
            inside, outside = x.clone(), x.clone()
            inside[0, :, 12, 12 + n3] += 5.0
            outside[0, :, 12, 12 + n3 + 1] += 5.0
            assert abs(net(inside)[0, 12, 12].item() - base) > 1e-6
            assert abs(net(outside)[0, 12, 12].item() - base) < 1e-6
