"""
Tests for the execution tracer functionality.
"""

import io
import sys
import pytest
from execution_tracer import enable_tracing

def test_basic_function_tracing():
    """Test basic function tracing functionality."""
    output = io.StringIO()
    enable_tracing(output)
    
    def test_func(x, y):
        z = x + y
        return z
    
    result = test_func(5, 3)
    
    output.seek(0)
    output_text = output.read()
    
    assert "Function test_func called with arguments:" in output_text
    assert "x = 5" in output_text
    assert "y = 3" in output_text
    assert "z = 8" in output_text
    assert "Return from test_func: 8" in output_text

def test_exception_tracing():
    """Test exception tracing functionality."""
    output = io.StringIO()
    enable_tracing(output)
    
    def test_func():
        x = 1 / 0
    
    with pytest.raises(ZeroDivisionError):
        test_func()
    
    output.seek(0)
    output_text = output.read()
    
    assert "ZeroDivisionError" in output_text
    assert "division by zero" in output_text

def test_slice_expression_tracing():
    """Test slice expression tracing functionality."""
    output = io.StringIO()
    enable_tracing(output)
    
    def test_func():
        arr = [1, 2, 3, 4, 5]
        result = arr[1:3]
        return result
    
    result = test_func()
    
    output.seek(0)
    output_text = output.read()
    
    assert "[1:3] = [1:3]" in output_text
    assert result == [2, 3]

def test_nested_function_tracing():
    """Test nested function tracing functionality."""
    output = io.StringIO()
    enable_tracing(output)
    
    def outer(x):
        def inner(y):
            return x + y
        return inner(x)
    
    result = outer(5)
    
    output.seek(0)
    output_text = output.read()
    
    assert "Function outer called with arguments:" in output_text
    assert "Function inner called with arguments:" in output_text
    assert "Return from inner: 10" in output_text
    assert "Return from outer: 10" in output_text
    assert result == 10 