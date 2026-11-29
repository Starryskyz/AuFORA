"""Full configuration, transfer, execution and readback on the supplied CGRA."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.integration
@pytest.mark.parametrize('batch', [1, 3])
def test_aufora_gemm(tmp_path, batch):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('CUDA GPU required')
    repo = Path(__file__).resolve().parents[1]
    report = tmp_path / 'gemm.json'
    subprocess.run([sys.executable, str(repo / 'scripts/run_aufora.py'),
                    '--aufora', os.environ.get('AUFORA_ROOT',str(repo.parent)), '--batch', str(batch), '--report', str(report),
                    '--max-cycles', '20000'], cwd=repo, check=True)
    data = json.loads(report.read_text())
    assert data['passed'] and data['resources_released']
    assert len(data['results']) == batch
    assert all(result['mismatches'] == 0 for result in data['results'])
