import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evalscope.service.app import create_app


@pytest.mark.parametrize('route', ['preview', 'invoke'])
@pytest.mark.parametrize('form', ['file-reference', 'object', 'inline-json'])
def test_perf_monitor_rejects_service_configuration(tmp_path: Path, route: str, form: str) -> None:
    config_path = tmp_path / 'monitor.json'
    config = {'endpoint': 'http://localhost:8001/metrics?token=private-token'}
    config_path.write_text(json.dumps(config), encoding='utf-8')
    value = {'file-reference': f'@{config_path}', 'object': config, 'inline-json': json.dumps(config)}[form]
    app = create_app(outputs=str(tmp_path))
    with (
        patch.object(Path, 'read_text', autospec=True, side_effect=Path.read_text) as read_text,
        patch('evalscope.service.blueprints.perf.run_in_subprocess') as run,
    ):
        response = app.test_client().post(
            f'/api/v1/perf/{route}',
            headers={'EvalScope-Task-Id': 'monitor-file-reference'},
            json={
                'model': 'stub',
                'dataset': 'openqa',
                'url': 'http://example.test/v1/chat/completions',
                'monitor': value,
            },
        )
    assert response.status_code == 400
    assert response.get_json() == {'error': 'Exporter monitoring is only available through the perf CLI and Python API'}
    assert all(call.args[0] != config_path for call in read_text.call_args_list)
    run.assert_not_called()
