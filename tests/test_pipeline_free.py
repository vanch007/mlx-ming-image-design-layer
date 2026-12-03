import mlx.core as mx
from mlx_ming_image_layer.pipeline import LayerDecomposePipeline


def test_stage_records_and_frees(tmp_path):
    p = LayerDecomposePipeline.__new__(LayerDecomposePipeline)
    p.free, p.stage_mem = True, {}
    with p.stage("a"):
        x = mx.random.normal((1024, 1024)); mx.eval(x @ x)
    rec = p.stage_mem["a"]
    assert rec["peak_gib"] > 0 and rec["seconds"] >= 0 and "end_active_gib" in rec and rec["rss_peak_so_far_gib"] > 0
    assert mx.get_cache_memory() == 0  # clear_cache ran


def test_free_is_default():
    import inspect
    assert inspect.signature(LayerDecomposePipeline.__init__).parameters["free"].default is True
