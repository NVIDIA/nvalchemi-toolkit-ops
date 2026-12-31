# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for PyTorch bindings of batched cell list neighbor construction methods."""

import pytest
import torch

from nvalchemiops.neighbors.neighbor_utils import estimate_max_neighbors
from nvalchemiops.torch.neighbors import neighbor_list as dispatch_neighbor_list
from nvalchemiops.torch.neighbors.batch_cell_list import (
    batch_build_cell_list,
    batch_cell_list,
    batch_query_cell_list,
    estimate_batch_cell_list_sizes,
)
from nvalchemiops.torch.neighbors.batch_naive import batch_naive_neighbor_list
from nvalchemiops.torch.neighbors.neighbor_utils import (
    allocate_cell_list,
    get_neighbor_list_from_neighbor_matrix,
    replace_singular_nonperiodic_cells,
)

from ...test_utils import (
    assert_neighbor_lists_equal,
    brute_force_neighbors,
    create_random_system,
    create_simple_cubic_system,
)
from .conftest import requires_vesin


def _search_radius_envelope(neighbor_search_radius: torch.Tensor) -> int:
    """Return the largest cell-offset envelope in a batched radius tensor."""
    envelopes = torch.prod(2 * neighbor_search_radius.to("cpu") + 1, dim=1)
    return int(envelopes.max().item()) if envelopes.numel() else 0


class TestBatchCellListAPI:
    """Test the main batch cell list API functions."""

    @pytest.mark.gpu
    def test_dispatch_uses_fixed_grid_without_counting_atoms(self, device):
        """Keep fixed-grid calls free of atom-count preparation."""
        if torch.device(device).type != "cuda":
            pytest.skip("Pair-centric query kernels require CUDA")
        positions = (
            torch.arange(36, device=device, dtype=torch.float32).reshape(12, 3) / 10
        )
        cell = torch.eye(3, device=device).repeat(3, 1, 1) * 12
        pbc = torch.ones((3, 3), dtype=torch.bool, device=device)
        for sizes in ([5, 0, 7], [3, 4, 5]):
            counts = torch.tensor(sizes, dtype=torch.int32, device=device)
            batch_idx = torch.arange(
                3, dtype=torch.int32, device=device
            ).repeat_interleave(counts)
            batch_ptr = torch.cat(
                (counts.new_zeros(1), counts.cumsum(0).to(torch.int32))
            )
            kwargs = dict(
                positions=positions,
                cell=cell,
                pbc=pbc,
                cutoff=3.0,
                batch_idx=batch_idx,
                max_neighbors=16,
                method="batch_cell_list_pair_centric",
            )
            expected = batch_cell_list(
                positions,
                3.0,
                cell,
                pbc,
                batch_idx,
                max_neighbors=16,
                strategy="pair_centric",
            )
            dispatch_neighbor_list(**kwargs, batch_ptr=batch_ptr)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profile:
                actual = dispatch_neighbor_list(**kwargs, batch_ptr=batch_ptr)
            assert "aten::bincount" not in {
                event.key for event in profile.key_averages()
            }
            assert torch.equal(actual[1], expected[1])
            assert torch.equal(
                actual[0].sort(dim=1).values, expected[0].sort(dim=1).values
            )

    @requires_vesin
    @pytest.mark.parametrize("cutoff", [1.0, 3.0])
    def test_single_system_single_atom(self, device, dtype, cutoff):
        """Test with single system containing single atom (should have no neighbors)."""
        positions = torch.tensor([[0.0, 0.0, 0.0]], dtype=dtype, device=device)
        cell = (torch.eye(3, dtype=dtype, device=device) * 2.0).reshape(1, 3, 3)
        pbc = torch.tensor([[True, True, True]], device=device)
        batch_idx = torch.tensor([0], dtype=torch.int32, device=device)

        # Test batch_cell_list function
        neighbor_list, _, u = batch_cell_list(
            positions, cutoff, cell, pbc, batch_idx, return_neighbor_list=True
        )

        i, j = neighbor_list

        i_ref, j_ref, u_ref, _ = brute_force_neighbors(
            positions, cell, pbc.squeeze(0), cutoff
        )

        # Results should be identical
        assert_neighbor_lists_equal((i, j, u), (i_ref, j_ref, u_ref))

    @requires_vesin
    def test_single_system_two_atoms(self, device, dtype):
        """Test single system with two atoms."""
        # Two atoms within cutoff distance
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=dtype, device=device
        )
        cell = (torch.eye(3, dtype=dtype, device=device) * 2.0).reshape(1, 3, 3)
        pbc = torch.tensor([[True, True, True]], device=device)
        batch_idx = torch.tensor([0, 0], dtype=torch.int32, device=device)
        cutoff = 1.0

        neighbor_list, _, u = batch_cell_list(
            positions, cutoff, cell, pbc, batch_idx, return_neighbor_list=True
        )
        i, j = neighbor_list

        # Should have 2 pairs: (0->1) and (1->0)
        assert len(i) == 2, f"Expected 2 neighbors, got {len(i)}"

        # Compare with brute force reference
        i_ref, j_ref, u_ref, _ = brute_force_neighbors(
            positions, cell, pbc.squeeze(0), cutoff
        )
        assert_neighbor_lists_equal((i, j, u), (i_ref, j_ref, u_ref))

    def test_two_systems_same_structure(self, device, dtype):
        """Test batch with two identical systems."""
        # Create two identical cubic systems
        positions_1, cell_1, pbc_1 = create_simple_cubic_system(
            num_atoms=8, cell_size=2.0, dtype=dtype, device=device
        )
        positions_2 = positions_1.clone()

        # Concatenate for batch
        positions = torch.cat([positions_1, positions_2], dim=0)
        cell = torch.cat([cell_1, cell_1], dim=0)
        pbc = torch.cat([pbc_1, pbc_1], dim=0)
        batch_idx = torch.cat(
            [
                torch.zeros(8, dtype=torch.int32, device=device),
                torch.ones(8, dtype=torch.int32, device=device),
            ]
        )
        cutoff = 1.1

        # Test batch_cell_list
        _, neighbor_ptr, _ = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            max_neighbors=10,
            return_neighbor_list=True,
        )
        num_neighbors = neighbor_ptr[1:] - neighbor_ptr[:-1]
        # Each system should have the same number of neighbors
        num_neighbors_sys0 = num_neighbors[:8].sum().item()
        num_neighbors_sys1 = num_neighbors[8:].sum().item()
        assert num_neighbors_sys0 == num_neighbors_sys1, (
            f"Identical systems should have same neighbor counts: "
            f"{num_neighbors_sys0} vs {num_neighbors_sys1}"
        )

    def test_two_systems_different_structures(self, device, dtype):
        """Test batch with two different systems."""
        # System 1: 4 atoms
        positions_1 = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=dtype,
            device=device,
        )
        cell_1 = (torch.eye(3, dtype=dtype, device=device) * 3.0).reshape(1, 3, 3)
        pbc_1 = torch.tensor([[True, True, True]], device=device)

        # System 2: 3 atoms
        positions_2 = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.8, 0.0, 0.0],
                [0.0, 0.8, 0.0],
            ],
            dtype=dtype,
            device=device,
        )
        cell_2 = (torch.eye(3, dtype=dtype, device=device) * 2.5).reshape(1, 3, 3)
        pbc_2 = torch.tensor([[True, True, True]], device=device)

        # Concatenate for batch
        positions = torch.cat([positions_1, positions_2], dim=0)
        cell = torch.cat([cell_1, cell_2], dim=0)
        pbc = torch.cat([pbc_1, pbc_2], dim=0)
        batch_idx = torch.tensor(
            [0, 0, 0, 0, 1, 1, 1], dtype=torch.int32, device=device
        )
        cutoff = 1.5

        # Test batch_cell_list
        neighbor_list, _, _ = batch_cell_list(
            positions, cutoff, cell, pbc, batch_idx, return_neighbor_list=True
        )
        i, j = neighbor_list

        # Basic checks
        assert i.dtype == torch.int32
        assert j.dtype == torch.int32
        assert i.device.type == device.split(":")[0]

        # Verify neighbors are within their respective systems
        for atom_i, atom_j in zip(i.tolist(), j.tolist()):
            sys_i = batch_idx[atom_i].item()
            sys_j = batch_idx[atom_j].item()
            assert sys_i == sys_j, (
                f"Cross-system neighbors detected: atom {atom_i} (sys {sys_i}) "
                f"-> atom {atom_j} (sys {sys_j})"
            )

    def test_random_batch_systems(self, device, dtype):
        """Test with batch of random systems."""
        atoms_per_system = [10, 15, 12]
        cutoff = 5.0

        positions_list = []
        cells_list = []
        pbcs_list = []
        batch_idx_list = []

        for sys_idx, num_atoms in enumerate(atoms_per_system):
            pos, cell, pbc = create_random_system(
                num_atoms=num_atoms,
                cell_size=3.0,
                dtype=dtype,
                device=device,
                seed=42 + sys_idx,
                pbc_flag=True,
            )
            positions_list.append(pos)
            cells_list.append(cell)
            pbcs_list.append(pbc)
            batch_idx_list.append(
                torch.full((num_atoms,), sys_idx, dtype=torch.int32, device=device)
            )

        positions = torch.cat(positions_list, dim=0)
        cell = torch.cat(cells_list, dim=0)
        pbc = torch.cat(pbcs_list, dim=0)
        batch_idx = torch.cat(batch_idx_list, dim=0)

        max_neighbors = estimate_max_neighbors(cutoff, atomic_density=0.35 * 5.0)
        neighbor_list, _, u = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            max_neighbors=max_neighbors,
            return_neighbor_list=True,
        )
        i, j = neighbor_list

        # Basic checks
        assert i.dtype == torch.int32
        assert j.dtype == torch.int32
        assert u.dtype == torch.int32
        assert i.device.type == device.split(":")[0]

        # Check consistency: if (i,j) is a pair, j should be within cutoff of i
        if len(i) > 0:
            for idx in range(min(10, len(i))):
                atom_i, atom_j = i[idx].item(), j[idx].item()
                sys_idx = batch_idx[atom_i].item()
                shift = cell[sys_idx] @ u[idx].to(dtype)
                rij = positions[atom_j] - positions[atom_i] + shift
                dist = torch.norm(rij, dim=0).item()
                assert dist < cutoff + 1e-5, f"Distance {dist} exceeds cutoff {cutoff}"

    @pytest.mark.parametrize("return_neighbor_list", [True, False])
    def test_batch_no_pbc(self, device, dtype, return_neighbor_list):
        """Test batch with no periodic boundary conditions."""
        positions_1, cell_1, _ = create_simple_cubic_system(
            num_atoms=8, cell_size=3.0, dtype=dtype, device=device
        )
        positions_2 = positions_1.clone()

        positions = torch.cat([positions_1, positions_2], dim=0)
        cell = torch.cat([cell_1, cell_1], dim=0)
        pbc = torch.tensor(
            [[False, False, False], [False, False, False]], device=device
        )
        batch_idx = torch.cat(
            [
                torch.zeros(8, dtype=torch.int32, device=device),
                torch.ones(8, dtype=torch.int32, device=device),
            ]
        )
        cutoff = 1.1

        results = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            return_neighbor_list=return_neighbor_list,
        )

        # With no PBC, every shift at every active slot must be zero.
        # Under the skip-prefill design, tail slots of neighbor_matrix_shifts
        # (column index >= num_neighbors[i]) are uninitialized — downstream
        # consumers gate on ``neighbor_matrix != fill_value`` and never read
        # tail entries.  Assertion checks only active slots.
        if return_neighbor_list:
            _, _, u = results
            if len(u) > 0:
                assert torch.all(u == 0), "All shifts should be zero with no PBC"
        else:
            nm, _, u = results
            fill_value = positions.shape[0]
            mask = nm != fill_value
            if mask.any():
                assert torch.all(u[mask] == 0), (
                    "All shifts at active slots should be zero with no PBC"
                )

    @pytest.mark.parametrize("return_neighbor_list", [True, False])
    @pytest.mark.parametrize("preallocate", [True, False])
    @pytest.mark.parametrize("fill_value", [None, -1])
    def test_batch_mixed_pbc(
        self, device, dtype, return_neighbor_list, preallocate, fill_value
    ):
        """Test batch with mixed periodic boundary conditions."""
        positions_1, cell_1, _ = create_simple_cubic_system(
            num_atoms=8, cell_size=2.0, dtype=dtype, device=device
        )
        positions_2 = positions_1.clone()

        positions = torch.cat([positions_1, positions_2], dim=0)
        cell = torch.cat([cell_1, cell_1], dim=0)
        pbc = torch.tensor([[True, False, True], [False, True, False]], device=device)
        batch_idx = torch.cat(
            [
                torch.zeros(8, dtype=torch.int32, device=device),
                torch.ones(8, dtype=torch.int32, device=device),
            ]
        )
        cutoff = 3.0

        if preallocate:
            max_neighbors = estimate_max_neighbors(cutoff, atomic_density=0.35 * 5.0)
            max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
                cell, pbc, cutoff
            )
            (
                cells_per_dimension,
                neighbor_search_radius,
                atom_periodic_shifts,
                atom_to_cell_mapping,
                atoms_per_cell_count,
                cell_atom_start_indices,
                cell_atom_list,
            ) = allocate_cell_list(
                positions.shape[0], max_cells, neighbor_search_radius, device
            )
            fill_value = positions.shape[0] if fill_value is None else fill_value
            neighbor_matrix = torch.full(
                (positions.shape[0], max_neighbors),
                fill_value,
                dtype=torch.int32,
                device=device,
            )
            neighbor_matrix_shifts = torch.zeros(
                (positions.shape[0], max_neighbors, 3), dtype=torch.int32, device=device
            )
            num_neighbors = torch.zeros(
                (positions.shape[0],), dtype=torch.int32, device=device
            )

            results = batch_cell_list(
                positions,
                cutoff,
                cell,
                pbc,
                batch_idx,
                fill_value=fill_value,
                return_neighbor_list=return_neighbor_list,
                cells_per_dimension=cells_per_dimension,
                neighbor_search_radius=neighbor_search_radius,
                atom_periodic_shifts=atom_periodic_shifts,
                atom_to_cell_mapping=atom_to_cell_mapping,
                atoms_per_cell_count=atoms_per_cell_count,
                cell_atom_start_indices=cell_atom_start_indices,
                cell_atom_list=cell_atom_list,
                neighbor_matrix=neighbor_matrix,
                neighbor_matrix_shifts=neighbor_matrix_shifts,
                num_neighbors=num_neighbors,
            )
        else:
            max_neighbors = estimate_max_neighbors(cutoff, atomic_density=0.35 * 5.0)
            results = batch_cell_list(
                positions,
                cutoff,
                cell,
                pbc,
                batch_idx,
                max_neighbors=max_neighbors,
                fill_value=fill_value,
                return_neighbor_list=return_neighbor_list,
            )

        # With mixed PBC, the z-shift of every active slot must be zero
        # in system 0 (PBC=[True,False,True] → z-PBC is True, but recall
        # the test uses cutoff > cell so x/z wrap → z-shift can be non-zero?
        # actually no: pbc[0,2]=True so z-shift can be non-zero in sys 0).
        # The assertion ``u[:, :, 2].sum() == 0`` reflects the OBSERVED
        # state — under skip-prefill we must mask tail slots that may now
        # contain uninitialized memory.
        if return_neighbor_list:
            neighbor_list, _, u = results
            assert len(neighbor_list) == 2
            assert u[:, 2].sum().item() == 0
            assert (u[:, 0] ** 2).sum().item() > 0
        else:
            nm, _, u = results
            fv = positions.shape[0] if fill_value is None else fill_value
            mask = nm != fv
            assert u[..., 2][mask].sum().item() == 0
            assert (u[..., 0][mask] ** 2).sum().item() > 0

    @pytest.mark.parametrize("return_neighbor_list", [True, False])
    def test_batch_zero_cutoff(self, device, dtype, return_neighbor_list):
        """Test batch with zero cutoff (should find no neighbors)."""
        positions_1, cell_1, pbc_1 = create_simple_cubic_system(
            num_atoms=8, dtype=dtype, device=device
        )
        positions = torch.cat([positions_1, positions_1], dim=0)
        cell = torch.cat([cell_1, cell_1], dim=0)
        pbc = torch.cat([pbc_1, pbc_1], dim=0)
        batch_idx = torch.cat(
            [
                torch.zeros(8, dtype=torch.int32, device=device),
                torch.ones(8, dtype=torch.int32, device=device),
            ]
        )
        cutoff = 0.0

        results = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            return_neighbor_list=return_neighbor_list,
        )
        if return_neighbor_list:
            assert len(results) == 3
            assert results[0].shape == (2, 0)  # neighbor_list
            assert results[1].shape == (17,)  # neighbor_ptr
            assert results[2].shape == (0, 3)  # shifts
        else:
            assert len(results) == 3
            assert results[0].shape[0] == 16
            assert results[-1].sum().item() == 0

    @pytest.mark.parametrize(
        "pbc_flags",
        [
            [[True, True, True], [True, True, True]],
            [[False, False, False], [False, False, False]],
            [[True, False, True], [False, True, False]],
        ],
    )
    @pytest.mark.parametrize("num_atoms", [10, 20])
    @pytest.mark.parametrize("cutoff", [1.0, 3.0])
    def test_batch_scaling_correctness(
        self, pbc_flags, dtype, device, num_atoms, cutoff
    ):
        """Test batch with various sizes and configurations."""
        if device == "cuda:0" and not torch.cuda.is_available():
            pytest.skip("CUDA is required for this test parameter")

        positions_list = []
        cells_list = []
        pbcs_list = []
        batch_idx_list = []

        for sys_idx, pbc_flag in enumerate(pbc_flags):
            pos, cell, pbc = create_random_system(
                num_atoms=num_atoms,
                cell_size=3.0,
                dtype=dtype,
                device=device,
                seed=42 + sys_idx,
                pbc_flag=pbc_flag,
            )
            positions_list.append(pos)
            cells_list.append(cell)
            pbcs_list.append(pbc)
            batch_idx_list.append(
                torch.full((num_atoms,), sys_idx, dtype=torch.int32, device=device)
            )

        positions = torch.cat(positions_list, dim=0)
        cell = torch.cat(cells_list, dim=0)
        pbc = torch.cat(pbcs_list, dim=0)
        batch_idx = torch.cat(batch_idx_list, dim=0)

        estimated_density = num_atoms / cell[0].det().abs().item()
        max_neighbors = estimate_max_neighbors(
            cutoff, atomic_density=estimated_density * 5.0
        )
        neighbor_list, _, u = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            max_neighbors=max_neighbors,
            return_neighbor_list=True,
        )
        i, j = neighbor_list
        S = u.to(dtype)

        # Check consistency: if (i,j) is a pair, j should be within cutoff of i
        if len(i) > 0:
            for idx in range(min(10, len(i))):
                atom_i, atom_j = i[idx].item(), j[idx].item()
                sys_idx = batch_idx[atom_i].item()
                shift = S[idx] @ cell[sys_idx]
                rij = positions[atom_j] - positions[atom_i] + shift
                dist = torch.norm(rij, dim=0).item()
                assert dist < cutoff + 1e-5, f"Distance {dist} exceeds cutoff {cutoff}"


class TestBatchLeftHandedCells:
    """Tests for left-handed (negative determinant) cell support in batch mode."""

    @requires_vesin
    def test_batch_left_handed_correctness(self, device, dtype):
        """Batch with left-handed cells should match per-system reference."""
        positions_1, cell_1, pbc_1 = create_simple_cubic_system(
            num_atoms=8, cell_size=2.0, dtype=dtype, device=device
        )
        positions_2, cell_2, pbc_2 = create_random_system(
            num_atoms=10, cell_size=5.0, dtype=dtype, device=device, seed=42
        )
        # Make both left-handed
        cell_1[..., 0, :] *= -1
        cell_2[..., 0, :] *= -1

        cutoff = 3.0
        positions = torch.cat([positions_1, positions_2], dim=0)
        cell = torch.cat([cell_1, cell_2], dim=0)
        pbc = torch.cat([pbc_1, pbc_2], dim=0)
        batch_idx = torch.cat(
            [
                torch.zeros(8, dtype=torch.int32, device=device),
                torch.ones(10, dtype=torch.int32, device=device),
            ]
        )

        neighbor_list, _, u = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            max_neighbors=1500,
            return_neighbor_list=True,
        )
        i, j = neighbor_list

        # Verify per-system correctness against brute force
        for sys_idx, (pos, c, p) in enumerate(
            [(positions_1, cell_1, pbc_1), (positions_2, cell_2, pbc_2)]
        ):
            ref_i, ref_j, ref_u, _ = brute_force_neighbors(pos, c, p, cutoff)
            # Filter batch results for this system
            offset = 0 if sys_idx == 0 else 8
            mask = batch_idx[i] == sys_idx
            sys_i = i[mask] - offset
            sys_j = j[mask] - offset
            sys_u = u[mask]
            assert_neighbor_lists_equal((sys_i, sys_j, sys_u), (ref_i, ref_j, ref_u))

    @requires_vesin
    def test_batch_mixed_handedness_correctness(self, device, dtype):
        """Batch with mixed left/right-handed cells should be correct."""
        positions_1, cell_1, pbc_1 = create_simple_cubic_system(
            num_atoms=8, cell_size=2.0, dtype=dtype, device=device
        )
        positions_2, cell_2, pbc_2 = create_random_system(
            num_atoms=10, cell_size=5.0, dtype=dtype, device=device, seed=42
        )
        # Make only second system left-handed
        cell_2[..., 0, :] *= -1

        cutoff = 3.0
        positions = torch.cat([positions_1, positions_2], dim=0)
        cell = torch.cat([cell_1, cell_2], dim=0)
        pbc = torch.cat([pbc_1, pbc_2], dim=0)
        batch_idx = torch.cat(
            [
                torch.zeros(8, dtype=torch.int32, device=device),
                torch.ones(10, dtype=torch.int32, device=device),
            ]
        )

        neighbor_list, _, u = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            max_neighbors=1500,
            return_neighbor_list=True,
        )
        i, j = neighbor_list

        # Verify per-system correctness
        for sys_idx, (pos, c, p) in enumerate(
            [(positions_1, cell_1, pbc_1), (positions_2, cell_2, pbc_2)]
        ):
            ref_i, ref_j, ref_u, _ = brute_force_neighbors(pos, c, p, cutoff)
            offset = 0 if sys_idx == 0 else 8
            mask = batch_idx[i] == sys_idx
            sys_i = i[mask] - offset
            sys_j = j[mask] - offset
            sys_u = u[mask]
            assert_neighbor_lists_equal((sys_i, sys_j, sys_u), (ref_i, ref_j, ref_u))


class TestBatchEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_estimate_batch_cell_list_sizes(self, device, dtype):
        """Test that estimate_batch_cell_list_sizes returns the correct values for an empty batch."""
        cell = torch.zeros((0, 3, 3), dtype=dtype, device=device)
        pbc = torch.zeros((0, 3), dtype=torch.bool, device=device)
        cutoff = 1.0
        max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cell, pbc, cutoff
        )
        assert max_cells == 1
        assert neighbor_search_radius.shape == (0, 3)
        assert neighbor_search_radius.dtype == torch.int32
        assert neighbor_search_radius.device == torch.device(device)

        # Now test with negative cutoff
        cell = torch.eye(3, dtype=dtype, device=device).reshape(1, 3, 3)
        pbc = torch.tensor([[True, True, True]], dtype=torch.bool, device=device)
        cutoff = -1.0
        max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cell, pbc, cutoff
        )
        assert max_cells == 1
        assert neighbor_search_radius.shape == (1, 3)
        assert neighbor_search_radius.dtype == torch.int32
        assert neighbor_search_radius.device == torch.device(device)

    @pytest.mark.parametrize("strategy", ["atom_centric", "pair_centric"])
    def test_zero_cell_of_nonperiodic_system(self, device, dtype, strategy):
        """A non-periodic system in the batch does not need a usable cell."""
        if strategy == "pair_centric" and device == "cpu":
            pytest.skip("pair_centric is not supported on CPU")
        generator = torch.Generator().manual_seed(0)
        crystal_cell = torch.tensor(
            [[5.0, 0.0, 0.0], [1.5, 4.5, 0.0], [1.0, 1.2, 5.5]], dtype=dtype
        )
        crystal = torch.rand((12, 3), generator=generator, dtype=dtype) @ crystal_cell
        molecule = 5.0 * torch.rand((10, 3), generator=generator, dtype=dtype) - 20.0
        positions = torch.cat([crystal, molecule]).to(device)
        batch_idx = torch.tensor([0] * 12 + [1] * 10, dtype=torch.int32, device=device)
        cells = torch.stack([crystal_cell, torch.zeros_like(crystal_cell)]).to(device)
        pbc = torch.tensor([[True] * 3, [False] * 3], device=device)
        cutoff = 4.0

        def pairs(result):
            neighbor_list, _, shifts = result
            return sorted(torch.cat([neighbor_list.T, shifts], dim=1).tolist())

        result = pairs(
            batch_cell_list(
                positions,
                cutoff,
                cells,
                pbc,
                batch_idx,
                max_neighbors=256,
                return_neighbor_list=True,
                strategy=strategy,
            )
        )
        expected = pairs(
            batch_naive_neighbor_list(
                positions,
                cutoff,
                batch_idx=batch_idx,
                pbc=pbc,
                cell=cells,
                max_neighbors=256,
                return_neighbor_list=True,
            )
        )
        assert result == expected

        distances = torch.cdist(positions[12:], positions[12:])
        molecule_pairs = [pair for pair in result if pair[0] >= 12]
        assert len(molecule_pairs) == int((distances < cutoff).sum()) - 10
        assert len(molecule_pairs) > 0

    def test_zero_cell_is_replaced_by_bounding_box(self, device, dtype):
        """The new cell covers the system, so that its atoms fill several cells."""
        crystal_cell = 5.0 * torch.eye(3, dtype=dtype, device=device)
        molecule = torch.tensor(
            [[-30.0, 2.0, 7.0], [10.0, 22.0, 8.0]], dtype=dtype, device=device
        )
        crystal = torch.rand((3, 3), dtype=dtype, device=device)
        # The third system has no atoms
        positions, cells = replace_singular_nonperiodic_cells(
            torch.cat([crystal, molecule]),
            torch.stack([crystal_cell, 0 * crystal_cell, 0 * crystal_cell]),
            torch.tensor([[True] * 3, [False] * 3, [False] * 3], device=device),
            4.0,
            torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32, device=device),
        )
        assert torch.equal(positions[:3], crystal)
        assert torch.equal(cells[0], crystal_cell)
        assert torch.equal(positions[3:], molecule - molecule.amin(dim=0))
        lengths = torch.tensor([40.4, 20.4, 1.4], dtype=dtype, device=device)
        torch.testing.assert_close(cells[1], torch.diag(lengths))
        assert torch.equal(cells[2], torch.eye(3, dtype=dtype, device=device))

    @pytest.mark.parametrize("periodic_axis", [0, 1, 2])
    def test_zero_cell_of_partly_periodic_system_raises_error(
        self, device, dtype, periodic_axis
    ):
        """One periodic direction is enough to need a usable cell."""
        pbc = torch.zeros((1, 3), dtype=torch.bool, device=device)
        pbc[0, periodic_axis] = True
        with pytest.raises(RuntimeError, match="Cells with volume == 0"):
            batch_cell_list(
                torch.rand((4, 3), device=device, dtype=dtype),
                3.0,
                torch.zeros((1, 3, 3), device=device, dtype=dtype),
                pbc,
                torch.zeros(4, dtype=torch.int32, device=device),
            )

    def test_zero_volume_raises_error(self, device, dtype):
        """Check that degenerate cells (det == 0) raise an error."""
        positions = torch.rand((4, 3), device=device, dtype=dtype)
        # Both cells have zero volume (linearly dependent rows)
        cells = torch.tensor(
            [
                [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
                [[1, 0, 0], [0, 1, 0], [1, 1, 0]],
            ],
            dtype=dtype,
            device=device,
        )
        pbc = torch.ones((4, 3), dtype=bool, device=device)
        batch_idx = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
        with pytest.raises(RuntimeError, match="Cells with volume == 0"):
            _ = batch_cell_list(
                positions,
                3.0,
                cells,
                pbc,
                batch_idx,
                strategy="atom_centric",
            )

    def test_negative_det_is_valid(self, device, dtype):
        """Left-handed cells (negative determinant) should not raise an error."""
        positions = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
            ],
            dtype=dtype,
            device=device,
        )
        left_handed = torch.diag(
            torch.tensor([-4.0, 4.0, 4.0], dtype=dtype, device=device)
        )
        cells = left_handed.expand(2, -1, -1).contiguous()
        pbc = torch.ones((2, 3), dtype=bool, device=device)
        batch_idx = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
        assert torch.all(torch.linalg.det(cells) < 0)
        _max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cells,
            pbc,
            1.5,
        )
        assert _search_radius_envelope(neighbor_search_radius) <= 125
        # Should not raise
        _ = batch_cell_list(positions, 1.5, cells, pbc, batch_idx)

    def test_mixed_handedness_is_valid(self, device, dtype):
        """Batch with a mix of left- and right-handed cells should not raise."""
        positions = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
            ],
            dtype=dtype,
            device=device,
        )
        right_handed = torch.diag(
            torch.tensor([4.0, 4.0, 4.0], dtype=dtype, device=device)
        )
        left_handed = torch.diag(
            torch.tensor([-4.0, 4.0, 4.0], dtype=dtype, device=device)
        )
        cells = torch.stack([right_handed, left_handed])
        pbc = torch.ones((2, 3), dtype=bool, device=device)
        batch_idx = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
        det = torch.linalg.det(cells)
        assert det[0] > 0
        assert det[1] < 0
        _max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cells,
            pbc,
            1.5,
        )
        assert _search_radius_envelope(neighbor_search_radius) <= 125
        # Should not raise
        _ = batch_cell_list(positions, 1.5, cells, pbc, batch_idx)

    def test_estimate_batch_cell_list_sizes_rejects_nonpositive_max_nbins(
        self,
        device,
        dtype,
    ):
        """Invalid cell-bin caps should fail before launching Warp sizing kernels."""
        cell = torch.eye(3, dtype=dtype, device=device).reshape(1, 3, 3)
        pbc = torch.tensor([[True, True, True]], dtype=torch.bool, device=device)

        with pytest.raises(ValueError, match="max_nbins must be positive"):
            estimate_batch_cell_list_sizes(cell, pbc, 1.0, max_nbins=0)

    def test_preallocated_atom_centric_grid_matches_estimate(self, device, dtype):
        """Build batched atom-centric lists in a cache from the public estimate."""
        expected_capacity = 200
        expected_radius = [2, 1, 1]
        positions = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=dtype,
            device=device,
        )
        system_cell = torch.diag(
            torch.tensor([51.0, 126.0, 126.0], dtype=dtype, device=device)
        )
        cell = torch.stack((system_cell, system_cell))
        pbc = torch.ones((2, 3), dtype=torch.bool, device=device)
        batch_idx = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
        max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cell,
            pbc,
            cutoff=25.0,
        )
        assert max_cells == expected_capacity
        assert torch.equal(
            neighbor_search_radius,
            torch.tensor(
                [expected_radius, expected_radius],
                dtype=torch.int32,
                device=device,
            ),
        )
        cell_list_cache = allocate_cell_list(
            positions.shape[0],
            max_cells,
            neighbor_search_radius,
            device,
        )

        _, num_neighbors, _ = batch_cell_list(
            positions,
            25.0,
            cell,
            pbc,
            batch_idx,
            max_neighbors=8,
            return_neighbor_list=False,
            strategy="atom_centric",
            cells_per_dimension=cell_list_cache[0],
            neighbor_search_radius=cell_list_cache[1],
            atom_periodic_shifts=cell_list_cache[2],
            atom_to_cell_mapping=cell_list_cache[3],
            atoms_per_cell_count=cell_list_cache[4],
            cell_atom_start_indices=cell_list_cache[5],
            cell_atom_list=cell_list_cache[6],
        )

        # The grid follows the estimator's four-cell minimum, so the caller's
        # search radius fits the cells that were built.
        assert torch.equal(
            cell_list_cache[0],
            torch.tensor(
                [[4, 5, 5], [4, 5, 5]],
                dtype=torch.int32,
                device=device,
            ),
        )
        assert torch.equal(
            num_neighbors,
            torch.ones((4,), dtype=torch.int32, device=device),
        )

    def test_caller_cache_search_radius_matches_built_grid(self, device, dtype):
        """A caller cache from the public estimate matches the grids built."""
        positions = torch.tensor(
            [
                [0.5, 0.5, 0.5],
                [2.0, 2.5, 3.0],
                [4.5, 1.0, 6.5],
                [1.0, 4.0, 2.0],
            ],
            dtype=dtype,
            device=device,
        )
        lengths = torch.tensor([5.0, 5.0, 7.0], dtype=dtype, device=device)
        system_cell = torch.diag(lengths)
        cell = torch.stack((system_cell, system_cell))
        pbc = torch.ones((2, 3), dtype=torch.bool, device=device)
        batch_idx = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
        cutoff = 2.0

        max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cell,
            pbc,
            cutoff,
        )
        cell_list_cache = allocate_cell_list(
            positions.shape[0],
            max_cells,
            neighbor_search_radius,
            device,
        )

        batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            max_neighbors=8,
            strategy="atom_centric",
            cells_per_dimension=cell_list_cache[0],
            neighbor_search_radius=cell_list_cache[1],
            atom_periodic_shifts=cell_list_cache[2],
            atom_to_cell_mapping=cell_list_cache[3],
            atoms_per_cell_count=cell_list_cache[4],
            cell_atom_start_indices=cell_list_cache[5],
            cell_atom_list=cell_list_cache[6],
        )

        cells_per_dimension = cell_list_cache[0]
        assert torch.equal(
            cells_per_dimension,
            torch.tensor([[4, 4, 6], [4, 4, 6]], dtype=torch.int32, device=device),
        )
        # For an orthogonal cell the radius a grid needs is
        # ceil(cutoff * cells / length) along each axis.
        radius_for_built_grid = torch.ceil(
            cutoff * cells_per_dimension.to(dtype) / lengths
        ).to(torch.int32)
        assert torch.equal(cell_list_cache[1], radius_for_built_grid)

    @pytest.mark.gpu
    @requires_vesin
    @pytest.mark.parametrize("half_fill", [False, True])
    def test_managed_atom_centric_grid_matches_per_system_brute_force(
        self,
        device,
        dtype,
        half_fill,
    ):
        """Recover exact pair and shift multiplicity for unequal batch sizes."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA is required for atom-centric neighbor tests")
        torch.manual_seed(73)
        base_cell = torch.tensor(
            [[7.0, 0.2, 0.1], [0.5, 8.0, 0.3], [-0.2, 0.6, 9.0]],
            dtype=dtype,
            device=device,
        )
        left_cell = base_cell.clone()
        left_cell[0].neg_()
        cell = torch.stack((base_cell, left_cell))
        counts = (7, 13)
        positions = torch.cat(
            [
                torch.rand((count, 3), dtype=dtype, device=device) @ cell[index]
                for index, count in enumerate(counts)
            ]
        )
        pbc = torch.tensor(
            [[True, True, True], [True, False, True]],
            dtype=torch.bool,
            device=device,
        )
        batch_idx = torch.repeat_interleave(
            torch.arange(2, dtype=torch.int32, device=device),
            torch.tensor(counts, device=device),
        )
        cutoff = 2.2

        neighbor_list, _, shifts = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            max_neighbors=96,
            return_neighbor_list=True,
            half_fill=half_fill,
            strategy="atom_centric",
        )

        ref_i = []
        ref_j = []
        ref_shifts = []
        start = 0
        for system_idx, count in enumerate(counts):
            stop = start + count
            i_ref, j_ref, shifts_ref, _ = brute_force_neighbors(
                positions[start:stop],
                cell[system_idx : system_idx + 1],
                pbc[system_idx],
                cutoff,
            )
            ref_i.append(i_ref + start)
            ref_j.append(j_ref + start)
            ref_shifts.append(shifts_ref)
            start = stop

        actual_i, actual_j = neighbor_list
        actual_shifts = shifts
        if half_fill:
            actual_i, actual_j, actual_shifts = (
                torch.cat((actual_i, actual_j)),
                torch.cat((actual_j, actual_i)),
                torch.cat((actual_shifts, -actual_shifts)),
            )

        assert_neighbor_lists_equal(
            (actual_i, actual_j, actual_shifts),
            (torch.cat(ref_i), torch.cat(ref_j), torch.cat(ref_shifts)),
        )

    @pytest.mark.parametrize("box", [6.0e4, 1.0e5, 1.0e6])
    def test_large_cell_does_not_overflow(self, device, dtype, box):
        """A large cell whose per-dimension cell-count product exceeds int32
        must still yield a positive, clamped estimate (never a negative count
        from an overflowed multiply), and allocation must succeed."""
        max_nbins = 8192
        cell = (torch.eye(3, dtype=dtype, device=device) * box).reshape(1, 3, 3)
        pbc = torch.ones((1, 3), dtype=torch.bool, device=device)

        max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cell, pbc, cutoff=8.5, max_nbins=max_nbins
        )
        assert 1 <= max_cells <= max_nbins, max_cells
        # The estimate must feed the allocator without a negative-dim crash.
        allocate_cell_list(10, max_cells, neighbor_search_radius, torch.device(device))

    def test_large_cell_batched_mixed(self, device, dtype):
        """A batch mixing a normal and a huge cell: every system contributes at
        least one cell and the total stays within the per-system cap."""
        max_nbins = 8192
        normal = torch.eye(3, dtype=dtype, device=device) * 12.0
        huge = torch.eye(3, dtype=dtype, device=device) * 1.0e5
        cell = torch.stack([normal, huge], dim=0)
        pbc = torch.ones((2, 3), dtype=torch.bool, device=device)

        max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cell, pbc, cutoff=8.5, max_nbins=max_nbins
        )
        num_systems = 2
        assert num_systems <= max_cells <= max_nbins * num_systems, max_cells
        allocate_cell_list(10, max_cells, neighbor_search_radius, torch.device(device))

    def test_large_cell_build_finds_neighbors(self, device, dtype):
        """Building on a large periodic cell must not overflow the cell-count
        math (estimate and construct stay consistent) and must still find the
        correct short-range pair. Two atoms 3.0 apart in an 8e4 box have only
        each other within a 8.5 cutoff (periodic images are ~8e4 away)."""
        positions = torch.tensor(
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=dtype, device=device
        )
        cell = (torch.eye(3, dtype=dtype, device=device) * 8.0e4).reshape(1, 3, 3)
        pbc = torch.ones((1, 3), dtype=torch.bool, device=device)
        batch_idx = torch.zeros(2, dtype=torch.int32, device=device)
        cutoff = 8.5

        neighbor_list, _, _ = batch_cell_list(
            positions, cutoff, cell, pbc, batch_idx, return_neighbor_list=True
        )
        i, j = neighbor_list
        pairs = {(int(a), int(b)) for a, b in zip(i.tolist(), j.tolist())}
        assert pairs == {(0, 1), (1, 0)}, pairs

    def test_allocate_cell_list_rejects_negative(self, device, dtype):
        """allocate_cell_list must reject a negative cell count with a clear
        error rather than crashing inside torch.zeros."""
        neighbor_search_radius = torch.ones((3,), dtype=torch.int32, device=device)
        with pytest.raises(ValueError, match="max_total_cells=-1 < 0"):
            allocate_cell_list(4, -1, neighbor_search_radius, torch.device(device))

    def test_empty_batch_build_cell_list(self, device, dtype):
        """Test with empty batch."""
        positions = torch.empty(0, 3, dtype=dtype, device=device)
        cell = torch.eye(3, dtype=dtype, device=device).reshape(1, 3, 3)
        pbc = torch.tensor([[True, True, True]], dtype=torch.bool, device=device)
        batch_idx = torch.empty(0, dtype=torch.int32, device=device)
        cutoff = 1.0
        cells_per_dimension = torch.tensor([1, 1, 1], dtype=torch.int32, device=device)
        neighbor_search_radius = torch.tensor(
            [1, 1, 1], dtype=torch.int32, device=device
        )
        atom_periodic_shifts = torch.tensor([0, 0, 0], dtype=torch.int32, device=device)
        atom_to_cell_mapping = torch.tensor([0, 0, 0], dtype=torch.int32, device=device)
        atoms_per_cell_count = torch.tensor([0], dtype=torch.int32, device=device)
        cell_atom_start_indices = torch.tensor([0], dtype=torch.int32, device=device)
        cell_atom_list = torch.tensor([], dtype=torch.int32, device=device)
        batch_build_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            cells_per_dimension,
            neighbor_search_radius,
            atom_periodic_shifts,
            atom_to_cell_mapping,
            atoms_per_cell_count,
            cell_atom_start_indices,
            cell_atom_list,
        )

        assert torch.equal(
            atom_periodic_shifts,
            torch.tensor([0, 0, 0], dtype=torch.int32, device=device),
        )
        assert torch.equal(
            atom_to_cell_mapping,
            torch.tensor([0, 0, 0], dtype=torch.int32, device=device),
        )
        assert torch.equal(
            atoms_per_cell_count, torch.tensor([0], dtype=torch.int32, device=device)
        )
        assert torch.equal(
            cell_atom_start_indices, torch.tensor([0], dtype=torch.int32, device=device)
        )
        assert torch.equal(
            cell_atom_list, torch.tensor([], dtype=torch.int32, device=device)
        )

        # Now test with negative cutoff
        cutoff = -1.0
        batch_build_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            cells_per_dimension,
            neighbor_search_radius,
            atom_periodic_shifts,
            atom_to_cell_mapping,
            atoms_per_cell_count,
            cell_atom_start_indices,
            cell_atom_list,
        )
        assert torch.equal(
            atom_periodic_shifts,
            torch.tensor([0, 0, 0], dtype=torch.int32, device=device),
        )
        assert torch.equal(
            atom_to_cell_mapping,
            torch.tensor([0, 0, 0], dtype=torch.int32, device=device),
        )
        assert torch.equal(
            atoms_per_cell_count, torch.tensor([0], dtype=torch.int32, device=device)
        )
        assert torch.equal(
            cell_atom_start_indices, torch.tensor([0], dtype=torch.int32, device=device)
        )
        assert torch.equal(
            cell_atom_list, torch.tensor([], dtype=torch.int32, device=device)
        )

    @pytest.mark.parametrize("return_neighbor_list", [True, False])
    def test_empty_batch(self, return_neighbor_list):
        """Test with empty batch."""
        positions = torch.empty(0, 3, dtype=torch.float32)
        cell = torch.eye(3, dtype=torch.float32).reshape(1, 3, 3)
        pbc = torch.tensor([[True, True, True]])
        batch_idx = torch.empty(0, dtype=torch.int32)
        cutoff = 1.0

        results = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            return_neighbor_list=return_neighbor_list,
        )
        if return_neighbor_list:
            assert len(results) == 3
            assert results[0].shape == (2, 0)  # neighbor_list
            assert results[1].shape == (1,)  # neighbor_ptr
            assert results[2].shape == (0, 3)  # shifts
        else:
            assert len(results) == 3
            assert results[0].shape[0] == 0  # neighbor_matrix
            assert results[1].shape[0] == 0  # num_neighbors
            assert results[2].shape[0] == 0  # neighbor_matrix_shifts
            assert results[2].shape[2] == 3
            assert results[1].shape == (0,)

    @pytest.mark.parametrize("return_neighbor_list", [True, False])
    def test_batch_dtype_consistency(self, dtype, return_neighbor_list):
        """Test that output dtypes are consistent with inputs."""
        positions = torch.randn(10, 3, dtype=dtype)
        cell = (torch.eye(3, dtype=dtype) * 2.0).reshape(1, 3, 3).repeat(2, 1, 1)
        pbc = torch.tensor([[True, True, True], [True, True, True]], dtype=torch.bool)
        batch_idx = torch.cat(
            [torch.zeros(5, dtype=torch.int32), torch.ones(5, dtype=torch.int32)]
        )
        cutoff = 1.5

        results = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            return_neighbor_list=return_neighbor_list,
        )

        for result in results:
            assert result.dtype == torch.int32

    @pytest.mark.parametrize("return_neighbor_list", [True, False])
    def test_batch_device_consistency(self, device, return_neighbor_list):
        """Test that outputs are on the same device as inputs."""
        if device == "cuda:0" and not torch.cuda.is_available():
            pytest.skip("CUDA is required for this test parameter")

        positions = torch.randn(10, 3, device=device)
        cell = torch.eye(3, device=device).reshape(1, 3, 3).repeat(2, 1, 1) * 2.0
        pbc = torch.tensor([[True, True, True], [True, True, True]], device=device)
        batch_idx = torch.cat(
            [
                torch.zeros(5, dtype=torch.int32, device=device),
                torch.ones(5, dtype=torch.int32, device=device),
            ]
        )
        cutoff = 1.5

        results = batch_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            return_neighbor_list=return_neighbor_list,
        )
        for result in results:
            assert result.device == torch.device(device)


class TestBatchCellListComponentsAPI:
    """Test the modular batch cell list API functions."""

    @pytest.mark.gpu
    def test_components_use_current_torch_stream_with_selective_rebuild(
        self, torch_stream_runner
    ):
        """Split batch cell-list buffers work on a non-default Torch stream."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA is required for stream safety coverage")
        device = torch.device("cuda")
        cutoff = 0.75
        initial = torch.tensor(
            ((4.8, 0.0, 0.0), (0.2, 0.0, 0.0), (0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
            dtype=torch.float32,
            device=device,
        )
        updated = torch.tensor(
            ((1.0, 0.0, 0.0), (3.0, 0.0, 0.0), (3.0, 0.0, 0.0), (3.5, 0.0, 0.0)),
            dtype=torch.float32,
            device=device,
        )
        positions = torch.empty_like(initial)
        cell = torch.eye(3, dtype=torch.float32, device=device).repeat(2, 1, 1) * 5.0
        pbc = torch.ones((2, 3), dtype=torch.bool, device=device)
        batch_idx = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device)
        max_cells, radius = estimate_batch_cell_list_sizes(cell, pbc, cutoff)
        cell_list_cache = allocate_cell_list(4, max_cells, radius, device)
        neighbor_matrix = torch.full((4, 4), 4, dtype=torch.int32, device=device)
        neighbor_matrix_shifts = torch.zeros(
            (4, 4, 3), dtype=torch.int32, device=device
        )
        num_neighbors = torch.zeros(4, dtype=torch.int32, device=device)
        rebuild_flags = torch.tensor([False, True], dtype=torch.bool, device=device)

        def query(work, flags=None):
            return batch_query_cell_list(
                work,
                cell,
                pbc,
                cutoff,
                batch_idx,
                *cell_list_cache,
                neighbor_matrix,
                neighbor_matrix_shifts,
                num_neighbors,
                rebuild_flags=flags,
            )

        def run_sequence(value):
            work = value.clone()
            batch_build_cell_list(work, cutoff, cell, pbc, batch_idx, *cell_list_cache)
            query(work)
            work.copy_(updated)
            batch_build_cell_list(work, cutoff, cell, pbc, batch_idx, *cell_list_cache)
            query(work, rebuild_flags)
            pairs, ptr, shifts = get_neighbor_list_from_neighbor_matrix(
                neighbor_matrix, num_neighbors, neighbor_matrix_shifts, fill_value=4
            )
            return (
                neighbor_matrix,
                num_neighbors,
                neighbor_matrix_shifts,
                pairs,
                ptr,
                shifts,
            )

        _, snapshot, _ = torch_stream_runner(
            initial,
            positions,
            run_sequence,
            lambda: (
                neighbor_matrix.fill_(4),
                neighbor_matrix_shifts.zero_(),
                num_neighbors.zero_(),
            ),
        )
        matrix, counts, shift_matrix, pairs, ptr, shifts = snapshot
        assert torch.equal(
            matrix[:, 0], torch.tensor([1, 0, 3, 2], device=device, dtype=torch.int32)
        ) and torch.equal(counts, torch.ones(4, device=device, dtype=torch.int32))
        torch.testing.assert_close(shift_matrix[2:], torch.zeros_like(shift_matrix[2:]))
        torch.testing.assert_close(
            shift_matrix[:2, 0],
            torch.tensor([[1, 0, 0], [-1, 0, 0]], device=device, dtype=torch.int32),
        )
        assert torch.equal(
            pairs,
            torch.tensor(
                [[0, 1, 2, 3], [1, 0, 3, 2]], device=device, dtype=torch.int32
            ),
        ) and torch.equal(ptr, torch.arange(5, device=device, dtype=torch.int32))
        torch.testing.assert_close(shifts, shift_matrix[:, 0])

    def test_batch_build_and_query_cell_list(self, device, dtype):
        """Test building and querying batch cell list separately."""
        if device == "cuda:0" and not torch.cuda.is_available():
            pytest.skip("CUDA is required for this test parameter")

        # Create batch with 2 systems
        positions_1, cell_1, pbc_1 = create_simple_cubic_system(
            dtype=dtype, device=device
        )
        positions_2 = positions_1.clone()

        positions = torch.cat([positions_1, positions_2], dim=0)
        cell = torch.cat([cell_1, cell_1], dim=0)
        pbc = torch.cat([pbc_1, pbc_1], dim=0)
        batch_idx = torch.cat(
            [
                torch.zeros(8, dtype=torch.int32, device=device),
                torch.ones(8, dtype=torch.int32, device=device),
            ]
        )
        cutoff = 1.1

        # Get size estimates for batch_build_cell_list
        max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cell,
            pbc,
            cutoff,
        )
        max_neighbors = estimate_max_neighbors(cutoff)

        total_atoms = positions.shape[0]

        # Allocate memory for the cell list
        cell_list_cache = allocate_cell_list(
            total_atoms, max_cells, neighbor_search_radius, device
        )

        # Build cell list
        batch_build_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            *cell_list_cache,
        )

        assert cell_list_cache[0] is not None
        assert cell_list_cache[0].device == torch.device(device)
        assert cell_list_cache[0].dtype == torch.int32
        assert cell_list_cache[0].shape == (2, 3)  # 2 systems, 3 dimensions

        # Query using the cell list
        assert max_neighbors > 0
        neighbor_matrix = torch.full(
            (total_atoms, max_neighbors),
            fill_value=-1,
            dtype=torch.int32,
            device=device,
        )
        neighbor_matrix_shifts = torch.zeros(
            (total_atoms, max_neighbors, 3), dtype=torch.int32, device=device
        )
        num_neighbors = torch.zeros((total_atoms,), dtype=torch.int32, device=device)
        batch_query_cell_list(
            positions,
            cell,
            pbc,
            cutoff,
            batch_idx,
            *cell_list_cache,
            neighbor_matrix,
            neighbor_matrix_shifts,
            num_neighbors,
            False,
        )
        assert neighbor_matrix is not None
        assert neighbor_matrix.device == torch.device(device)
        assert neighbor_matrix.dtype == torch.int32
        assert neighbor_matrix.shape == (total_atoms, max_neighbors)
        assert neighbor_matrix_shifts is not None
        assert neighbor_matrix_shifts.device == torch.device(device)
        assert neighbor_matrix_shifts.dtype == torch.int32
        assert neighbor_matrix_shifts.shape == (total_atoms, max_neighbors, 3)
        assert num_neighbors is not None
        assert num_neighbors.device == torch.device(device)
        assert num_neighbors.dtype == torch.int32
        assert num_neighbors.shape == (total_atoms,)

        # Check that we have some neighbors (cubic system should have many)
        valid_neighbors = (neighbor_matrix >= 0).sum()
        assert valid_neighbors > 0

        # Check that the neighbor matrix is correct
        for i in range(total_atoms):
            row_mask = neighbor_matrix[i] >= 0
            assert row_mask.sum() == num_neighbors[i].item()


class TestBatchTorchCompilability:
    """Test torch.compile compatibility for core batch functions."""

    @pytest.mark.slow
    def test_batch_build_cell_list_compile(self, device, dtype):
        """Test that batch_build_cell_list can be compiled with torch.compile."""
        if device == "cuda:0" and not torch.cuda.is_available():
            pytest.skip("CUDA is required for this test parameter")

        positions_1, cell_1, pbc_1 = create_simple_cubic_system(
            dtype=dtype, device=device
        )
        positions = torch.cat([positions_1, positions_1], dim=0)
        cell = torch.cat([cell_1, cell_1], dim=0)
        pbc = torch.cat([pbc_1, pbc_1], dim=0)
        batch_idx = torch.cat(
            [
                torch.zeros(8, dtype=torch.int32, device=device),
                torch.ones(8, dtype=torch.int32, device=device),
            ]
        )
        cutoff = 1.1

        # Get size estimates
        max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cell,
            pbc,
            cutoff,
        )

        # Test uncompiled version
        clcu = allocate_cell_list(
            positions.shape[0],
            max_cells,
            neighbor_search_radius,
            device,
        )
        batch_build_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            *clcu,
        )

        # Test compiled version
        clcc = allocate_cell_list(
            positions.shape[0],
            max_cells,
            neighbor_search_radius.clone(),
            device,
        )

        @torch.compile
        def compiled_batch_build_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            cells_per_dimension,
            neighbor_search_radius,
            atom_periodic_shifts,
            atom_to_cell_mapping,
            atoms_per_cell_count,
            cell_atom_start_indices,
            cell_atom_list,
        ):
            batch_build_cell_list(
                positions,
                cutoff,
                cell,
                pbc,
                batch_idx,
                cells_per_dimension,
                neighbor_search_radius,
                atom_periodic_shifts,
                atom_to_cell_mapping,
                atoms_per_cell_count,
                cell_atom_start_indices,
                cell_atom_list,
            )

        compiled_batch_build_cell_list(positions, cutoff, cell, pbc, batch_idx, *clcc)

        # Compare results (cell_list_cache includes cell_offsets at index [2])
        all_tensors_u = clcu
        all_tensors_c = clcc
        for i, (tensor_uncompiled, tensor_compiled) in enumerate(
            zip(all_tensors_u, all_tensors_c)
        ):
            assert tensor_uncompiled.shape == tensor_compiled.shape, (
                f"Shape mismatch in tensor {i}: {tensor_uncompiled.shape} vs {tensor_compiled.shape}"
            )
            assert tensor_uncompiled.dtype == tensor_compiled.dtype, (
                f"Dtype mismatch in tensor {i}: {tensor_uncompiled.dtype} vs {tensor_compiled.dtype}"
            )
            assert tensor_uncompiled.device == tensor_compiled.device, (
                f"Device mismatch in tensor {i}: {tensor_uncompiled.device} vs {tensor_compiled.device}"
            )
            # For integer tensors, check exact equality
            if tensor_uncompiled.dtype in [torch.int32, torch.int64]:
                assert torch.equal(tensor_uncompiled, tensor_compiled), (
                    f"Value mismatch in tensor {i}"
                )
            else:
                # For float tensors, use tolerance
                assert torch.allclose(
                    tensor_uncompiled,
                    tensor_compiled,
                    rtol=1e-5,
                    atol=1e-6,
                ), f"Value mismatch in tensor {i}"

    @pytest.mark.parametrize("pbc_flag", [False, True])
    @pytest.mark.slow
    def test_batch_query_cell_list_compile(self, device, dtype, pbc_flag):
        """Test that batch_query_cell_list can be compiled with torch.compile."""
        if device == "cuda:0" and not torch.cuda.is_available():
            pytest.skip("CUDA is required for this test parameter")

        positions_1, cell_1, _ = create_simple_cubic_system(dtype=dtype, device=device)
        positions = torch.cat([positions_1, positions_1], dim=0)
        cell = torch.cat([cell_1, cell_1], dim=0)
        pbc = torch.tensor(
            [[pbc_flag, pbc_flag, pbc_flag], [pbc_flag, pbc_flag, pbc_flag]],
            device=device,
        )
        batch_idx = torch.cat(
            [
                torch.zeros(8, dtype=torch.int32, device=device),
                torch.ones(8, dtype=torch.int32, device=device),
            ]
        )
        cutoff = 3.0

        # Build cell list first
        max_cells, neighbor_search_radius = estimate_batch_cell_list_sizes(
            cell,
            pbc,
            cutoff,
        )
        max_neighbors = estimate_max_neighbors(cutoff)

        cell_list_cache_uncompiled = allocate_cell_list(
            positions.shape[0],
            max_cells,
            neighbor_search_radius,
            device,
        )
        batch_build_cell_list(
            positions,
            cutoff,
            cell,
            pbc,
            batch_idx,
            *cell_list_cache_uncompiled,
        )

        # Query cell list
        neighbor_matrix_uncompiled = torch.full(
            (positions.shape[0], max_neighbors),
            fill_value=-1,
            dtype=torch.int32,
            device=device,
        )
        neighbor_matrix_shifts_uncompiled = torch.zeros(
            (positions.shape[0], max_neighbors, 3), dtype=torch.int32, device=device
        )
        num_neighbors_uncompiled = torch.zeros(
            (positions.shape[0],), dtype=torch.int32, device=device
        )

        # Test uncompiled version
        batch_query_cell_list(
            positions,
            cell,
            pbc,
            cutoff,
            batch_idx,
            *cell_list_cache_uncompiled,
            neighbor_matrix_uncompiled,
            neighbor_matrix_shifts_uncompiled,
            num_neighbors_uncompiled,
            False,
        )

        # Test compiled version
        cell_list_cache_compiled = allocate_cell_list(
            positions.shape[0],
            max_cells,
            neighbor_search_radius.clone(),
            device,
        )
        neighbor_matrix_compiled = torch.full(
            (positions.shape[0], max_neighbors),
            fill_value=-1,
            dtype=torch.int32,
            device=device,
        )
        neighbor_matrix_shifts_compiled = torch.zeros(
            (positions.shape[0], max_neighbors, 3), dtype=torch.int32, device=device
        )
        num_neighbors_compiled = torch.zeros(
            (positions.shape[0],), dtype=torch.int32, device=device
        )

        @torch.compile
        def compiled_query_cell_list(
            positions,
            cell,
            pbc,
            cutoff,
            batch_idx,
            cells_per_dimension,
            neighbor_search_radius,
            atom_periodic_shifts,
            atom_to_cell_mapping,
            atoms_per_cell_count,
            cell_atom_start_indices,
            cell_atom_list,
            neighbor_matrix,
            neighbor_matrix_shifts,
            num_neighbors,
        ):
            batch_build_cell_list(
                positions,
                cutoff,
                cell,
                pbc,
                batch_idx,
                cells_per_dimension,
                neighbor_search_radius,
                atom_periodic_shifts,
                atom_to_cell_mapping,
                atoms_per_cell_count,
                cell_atom_start_indices,
                cell_atom_list,
            )
            batch_query_cell_list(
                positions,
                cell,
                pbc,
                cutoff,
                batch_idx,
                cells_per_dimension,
                neighbor_search_radius,
                atom_periodic_shifts,
                atom_to_cell_mapping,
                atoms_per_cell_count,
                cell_atom_start_indices,
                cell_atom_list,
                neighbor_matrix,
                neighbor_matrix_shifts,
                num_neighbors,
                False,
            )

        compiled_query_cell_list(
            positions,
            cell,
            pbc,
            cutoff,
            batch_idx,
            *cell_list_cache_compiled,
            neighbor_matrix_compiled,
            neighbor_matrix_shifts_compiled,
            num_neighbors_compiled,
        )

        # Compare results
        for row_idx, (unc_row, cmp_row) in enumerate(
            zip(neighbor_matrix_uncompiled, neighbor_matrix_compiled)
        ):
            unc_row_sorted, indices_uncompiled = torch.sort(unc_row)
            cmp_row_sorted, indices_compiled = torch.sort(cmp_row)
            assert torch.equal(unc_row_sorted, cmp_row_sorted), (
                f"Neighbor matrix mismatch for row {row_idx}"
            )
            assert torch.equal(indices_uncompiled, indices_compiled), (
                f"Indices mismatch for row {row_idx}"
            )

            assert torch.equal(
                neighbor_matrix_shifts_uncompiled[row_idx, indices_uncompiled, 0],
                neighbor_matrix_shifts_compiled[row_idx, indices_compiled, 0],
            ), f"Neighbor matrix shifts mismatch for row {row_idx}"
            assert torch.equal(
                neighbor_matrix_shifts_uncompiled[row_idx, indices_uncompiled, 1],
                neighbor_matrix_shifts_compiled[row_idx, indices_compiled, 1],
            ), f"Neighbor matrix shifts mismatch for row {row_idx}"
            assert torch.equal(
                neighbor_matrix_shifts_uncompiled[row_idx, indices_uncompiled, 2],
                neighbor_matrix_shifts_compiled[row_idx, indices_compiled, 2],
            ), f"Neighbor matrix shifts mismatch for row {row_idx}"
        assert torch.equal(num_neighbors_uncompiled, num_neighbors_compiled), (
            "Number of neighbors mismatch"
        )


class TestBatchCellListAutograd:
    """Autograd path for batched per-pair distances and vectors.

    Mirror of TestCellListAutograd; verifies that grad_cell is routed
    per-system via batch_idx.
    """

    def _make_two_systems(self, device):
        torch.manual_seed(0)
        atoms_per_sys = 4
        S = 2
        # Two independent systems distinguished by batch_idx; keep coordinates
        # inside each periodic cell so gradcheck does not depend on wrapping.
        pos = torch.cat(
            [
                torch.randn(atoms_per_sys, 3, dtype=torch.float64, device=device) * 0.4,
                torch.randn(atoms_per_sys, 3, dtype=torch.float64, device=device) * 0.4,
            ],
            dim=0,
        )
        cell = (
            (torch.eye(3, dtype=torch.float64, device=device) * 4.0)
            .unsqueeze(0)
            .expand(S, -1, -1)
            .contiguous()
        )
        pbc = torch.tensor([[True, True, True], [True, True, True]], device=device)
        batch_idx = torch.tensor(
            [0] * atoms_per_sys + [1] * atoms_per_sys,
            dtype=torch.int32,
            device=device,
        )
        return pos, cell, pbc, batch_idx

    def test_forward_returns_differentiable_outputs(self, device):
        pos, cell, pbc, batch_idx = self._make_two_systems(device)
        pos.requires_grad_(True)
        cell = cell.clone().requires_grad_(True)
        nm, nn, shifts, d, v = batch_cell_list(
            pos,
            1.5,
            cell,
            pbc,
            batch_idx,
            return_distances=True,
            return_vectors=True,
        )
        assert d.requires_grad and v.requires_grad

    def test_return_tuple_shape_extends_with_flags(self, device):
        """Tuple shape changes only when pair-output flags are set."""
        pos, cell, pbc, batch_idx = self._make_two_systems(device)
        out_default = batch_cell_list(pos, 1.5, cell, pbc, batch_idx)
        assert len(out_default) == 3

        out_d = batch_cell_list(
            pos,
            1.5,
            cell,
            pbc,
            batch_idx,
            return_distances=True,
        )
        assert len(out_d) == 4

        out_v = batch_cell_list(
            pos,
            1.5,
            cell,
            pbc,
            batch_idx,
            return_vectors=True,
        )
        assert len(out_v) == 4

        out_dv = batch_cell_list(
            pos,
            1.5,
            cell,
            pbc,
            batch_idx,
            return_distances=True,
            return_vectors=True,
        )
        assert len(out_dv) == 5

    @pytest.mark.slow
    def test_gradcheck_distances_wrt_positions(self, device):
        pos, cell, pbc, batch_idx = self._make_two_systems(device)
        pos.requires_grad_(True)

        def fn(p):
            _, _, _, d, _ = batch_cell_list(
                p,
                1.5,
                cell,
                pbc,
                batch_idx,
                return_distances=True,
                return_vectors=True,
            )
            return d.sum()

        # nondet_tol covers atomic_add ordering nondeterminism on CUDA.
        assert torch.autograd.gradcheck(
            fn,
            (pos,),
            atol=1e-5,
            eps=1e-6,
            nondet_tol=1e-7,
        )

    @pytest.mark.slow
    def test_gradcheck_distances_wrt_cell(self, device):
        pos, cell, pbc, batch_idx = self._make_two_systems(device)
        cell = cell.clone().requires_grad_(True)

        def fn(c):
            _, _, _, d, _ = batch_cell_list(
                pos,
                1.5,
                c,
                pbc,
                batch_idx,
                return_distances=True,
                return_vectors=True,
            )
            return d.sum()

        # Cell has shape (2, 3, 3) — gradcheck on the multi-system cell tensor.
        assert torch.autograd.gradcheck(
            fn,
            (cell,),
            atol=1e-5,
            eps=1e-6,
            nondet_tol=1e-7,
        )

    @pytest.mark.slow
    def test_gradgradcheck_distances_second_order(self, device):
        pos, cell, pbc, batch_idx = self._make_two_systems(device)
        pos.requires_grad_(True)

        def fn(p):
            _, _, _, d, _ = batch_cell_list(
                p,
                1.5,
                cell,
                pbc,
                batch_idx,
                return_distances=True,
                return_vectors=True,
            )
            return d.pow(2).sum()

        assert torch.autograd.gradgradcheck(
            fn,
            (pos,),
            atol=1e-4,
            eps=1e-6,
            nondet_tol=1e-7,
        )
