from unittest.mock import Mock, call

from qdrant_client.http.exceptions import ResponseHandlingException

from src.personalizerecommender.vectorstore import QdrantVectorStore


def test_upsert_retries_response_disconnect(monkeypatch):
    client = Mock()
    client.upsert.side_effect = [
        ResponseHandlingException(ConnectionError("server disconnected")),
        None,
    ]
    store = QdrantVectorStore(client=client, collection="test-rag")
    points = [object()]
    sleep = Mock()
    monkeypatch.setattr("src.personalizerecommender.vectorstore.time.sleep", sleep)

    store._upsert_points(points)

    assert client.upsert.call_args_list == [
        call(collection_name="test-rag", points=points, wait=True),
        call(collection_name="test-rag", points=points, wait=True),
    ]
    sleep.assert_called_once_with(0.5)


def test_upsert_retries_response_timeout(monkeypatch):
    client = Mock()
    client.upsert.side_effect = [
        ResponseHandlingException(TimeoutError("timed out")),
        None,
    ]
    store = QdrantVectorStore(client=client, collection="test-rag")
    monkeypatch.setattr("src.personalizerecommender.vectorstore.time.sleep", Mock())

    store._upsert_points([object()])

    assert client.upsert.call_count == 2
    assert store.timeout == 120.0