"""
Shared pytest fixtures for the lime-timeseries project.
"""
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock
import numpy as np
import pytest


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def mock_config():
    """Mock configuration object."""
    config = Mock()
    config.data_path = "/tmp/test_data"
    config.model_path = "/tmp/test_model"
    config.output_path = "/tmp/test_output"
    config.verbose = False
    config.random_seed = 42
    return config


@pytest.fixture
def sample_time_series():
    """Generate sample time series data for testing."""
    np.random.seed(42)
    n_samples = 100
    n_features = 3
    data = np.random.randn(n_samples, n_features)
    # Add some trend
    data[:, 0] += np.linspace(0, 10, n_samples)
    # Add some seasonality
    data[:, 1] += np.sin(np.linspace(0, 4 * np.pi, n_samples))
    return data


@pytest.fixture
def sample_labels():
    """Generate sample labels for testing."""
    np.random.seed(42)
    return np.random.randint(0, 2, size=100)


@pytest.fixture
def mock_model():
    """Mock machine learning model."""
    model = Mock()
    model.predict = MagicMock(return_value=np.array([0.7, 0.3, 0.8, 0.2]))
    model.predict_proba = MagicMock(return_value=np.array([[0.3, 0.7], [0.7, 0.3], [0.2, 0.8], [0.8, 0.2]]))
    model.feature_names_in_ = np.array(['feature_1', 'feature_2', 'feature_3'])
    return model


@pytest.fixture
def mock_explainer():
    """Mock LIME explainer."""
    explainer = Mock()
    explanation = Mock()
    explanation.as_list = MagicMock(return_value=[('feature_1', 0.5), ('feature_2', -0.3), ('feature_3', 0.2)])
    explanation.as_map = MagicMock(return_value={1: [(0, 0.5), (1, -0.3), (2, 0.2)]})
    explanation.show_in_notebook = MagicMock()
    explanation.save_to_file = MagicMock()
    explainer.explain_instance = MagicMock(return_value=explanation)
    return explainer


@pytest.fixture
def sample_file_paths(temp_dir):
    """Create sample file paths in temporary directory."""
    paths = {
        'input': temp_dir / "input.csv",
        'output': temp_dir / "output.csv",
        'model': temp_dir / "model.pkl",
        'config': temp_dir / "config.json"
    }
    return paths


@pytest.fixture
def numpy_random_state():
    """Set and restore numpy random state."""
    original_state = np.random.get_state()
    np.random.seed(42)
    yield
    np.random.set_state(original_state)


@pytest.fixture(autouse=True)
def reset_imports():
    """Reset module imports between tests to avoid state leakage."""
    yield
    # Clean up any cached imports if needed
    import sys
    modules_to_remove = [mod for mod in sys.modules if mod.startswith('lime_timeseries')]
    for mod in modules_to_remove:
        if mod in sys.modules:
            del sys.modules[mod]