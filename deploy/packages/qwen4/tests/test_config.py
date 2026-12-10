"""Official scalar geometry fixture, not downloaded checkpoint parity."""
import copy
import sys
from pathlib import Path
from typing import Any
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'units'))
from models.qwen4_config import Qwen4Config, state_layout


def config() -> dict[str, Any]:
    return {'model_type':'qwen4_moe','quantization_config':{'quant_method':'fp8','activation_scheme':'dynamic','weight_block_size':[128,128]},'text_config':{'model_type':'qwen4_moe_text','num_hidden_layers':40,'layer_types':['linear_attention','linear_attention','linear_attention','full_attention']*10,'hidden_size':2048,'num_attention_heads':16,'num_key_value_heads':2,'head_dim':256,'linear_num_key_heads':16,'linear_num_value_heads':32,'linear_key_head_dim':128,'linear_value_head_dim':128,'linear_conv_kernel_dim':4,'indexer_n_heads':4,'indexer_kv_heads':1,'indexer_head_dim':128,'indexer_compress_ratio':4,'indexer_budget':2048,'hc_count':4,'hc_lowrank':256,'num_experts':256,'num_experts_per_tok':8,'moe_intermediate_size':512,'shared_expert_intermediate_size':512,'ple_layer_ids':[2],'ngram_size':3,'heads_per_ngram':8,'ple_embed_dim':2048,'ple_conv_kernel_size':4,'vocab_size':248320,'eos_token_id':248044}}


def test_official_geometry():
    c=Qwen4Config.from_hf(config()); c.validate_35b()
    assert c.block_topk==512 and c.ple_layers==(1,)
    assert c.conv_channels==8192
    states=state_layout(c,16)
    for kind,count in [('gdn.slots',30),('kv.paged',10),('qsa.index',10),('qsa.pending',10),('ple.slots',1)]:
        assert sum(s.kind==kind for s in states)==count
    ple=next(s for s in states if s.kind=='ple.slots')
    assert ple.layer==1 and ple.tensors['conv']==((8192,9),'bf16')
    idx=next(s for s in states if s.kind=='qsa.index')
    assert idx.tensors['key']==((4,1,128),'bf16') and idx.tokens_per_item==16
    gdn=next(s for s in states if s.kind=='gdn.slots')
    assert gdn.tensors['temporal']==((32,128,128),'f32')


@pytest.mark.parametrize('key,value',[('indexer_budget',2047),('num_experts_per_tok',257),('ple_layer_ids',[0]),('num_key_value_heads',3),('ple_embed_dim',2049)])
def test_invalid_shape(key,value):
    cfg=config(); cfg['text_config'][key]=value
    with pytest.raises(ValueError): Qwen4Config.from_hf(cfg)


def test_fp8_and_page_guard():
    cfg=config(); cfg['quantization_config']['weight_block_size']=[64,128]
    with pytest.raises(ValueError): Qwen4Config.from_hf(cfg)
    with pytest.raises(ValueError): state_layout(Qwen4Config.from_hf(config()),15)


def test_minimal_heterogeneous_prefix():
    cfg=copy.deepcopy(config()); cfg['text_config']['num_hidden_layers']=4; cfg['text_config']['layer_types']=cfg['text_config']['layer_types'][:4]
    c=Qwen4Config.from_hf(cfg)
    assert len(state_layout(c,16))==7
    with pytest.raises(ValueError): c.validate_35b()
