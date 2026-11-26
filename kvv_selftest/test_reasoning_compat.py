"""Offline regression tests: alias handling and lossless SSE accumulation."""
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_chunk import ChoiceDelta

from tests.helper import get_reasoning_text
from tests.k3_features.conftest import _StreamAccumulator


@pytest.mark.parametrize('factory', [
    dict,
    SimpleNamespace,
    lambda **fields: ChatCompletionMessage(role='assistant', **fields),
    ChoiceDelta,
], ids=['dict', 'object', 'sdk-message', 'sdk-delta'])
@pytest.mark.parametrize('fields,expected', [
    ({'reasoning': 'vllm reasoning'}, 'vllm reasoning'),
    ({'reasoning_content': 'moonshot reasoning'}, 'moonshot reasoning'),
    ({'reasoning_content': None, 'reasoning': 'fallback'}, 'fallback'),
    ({'reasoning_content': 'same', 'reasoning': 'same'}, 'same'),
    ({'reasoning_content': '', 'reasoning': 'not selected'}, ''),
    ({'reasoning': None}, ''),
    ({'content': 'Final answer is not reasoning'}, ''),
    ({}, ''),
])
def test_reasoning_aliases(factory, fields, expected):
    assert get_reasoning_text(factory(**fields)) == expected


@pytest.mark.parametrize('field', ['reasoning', 'reasoning_content'])
def test_stream_preserves_reasoning_and_answer(field):
    accumulator = _StreamAccumulator()
    for delta, finish in [
        ({'role': 'assistant', field: 'First '}, None),
        ({field: 'then second.'}, None),
        ({'content': 'Answer'}, None),
        ({}, 'stop'),
    ]:
        accumulator.add({
            'id': 'test-stream', 'created': 1, 'model': 'test-model',
            'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}],
        })
    result = accumulator.result()
    choice = result['choices'][0]
    assert get_reasoning_text(choice['message']) == 'First then second.'
    assert choice['message']['content'] == 'Answer'
    assert choice['finish_reason'] == 'stop'
    assert 'tool_calls' not in choice['message']
