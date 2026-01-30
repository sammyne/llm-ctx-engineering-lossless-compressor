import json
import hashlib
import os
from datetime import datetime
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, asdict, field
from pathlib import Path
import pickle

@dataclass
class ContentPointer:
    """指向文件存储内容的指针"""
    pointer_type: str = "file_pointer"
    content_hash: str = ""  # 内容哈希，用于完整性校验
    file_path: str = ""     # 存储路径
    metadata: Dict[str, Any]  = field(default_factory=dict)  # 元数据（token数、时间戳、摘要等）
    summary: str = ""       # 可选的内容摘要
    
    def to_message_content(self) -> str:
        """序列化为消息内容"""
        return f"[POINTER:{json.dumps(asdict(self), ensure_ascii=False)}]"
    
    @classmethod
    def from_message_content(cls, content: str) -> Optional["ContentPointer"]:
        """从消息内容反序列化"""
        if not content.startswith("[POINTER:"):
            return None
        try:
            json_str = content[9:-1]  # 去掉 [POINTER: 和 ]
            data = json.loads(json_str)
            return cls(**data)
        except:
            return None

from langchain.messages import AnyMessage, AIMessage, HumanMessage, ToolMessage

class ReversibleContextCompressor:
    """
    可逆上下文压缩中间件
    策略：将陈旧的工具结果卸载到文件，用指针替代
    """
    
    def __init__(
        self,
        storage_dir: str = "./context_storage",
        compress_threshold: int = 4,  # 距离最新消息超过N条时压缩
        min_content_length: int = 200,  # 最小压缩长度（字符）
        on_compress: Optional[Callable] = None,
        on_decompress: Optional[Callable] = None
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.compress_threshold = compress_threshold
        self.min_content_length = min_content_length
        self.on_compress = on_compress
        self.on_decompress = on_compress
        
        # 内存缓存，避免重复IO
        self._cache: Dict[str, Any] = {}
        
    def _generate_hash(self, content: str) -> str:
        """生成内容哈希"""
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def _get_storage_path(self, content_hash: str) -> Path:
        """获取存储路径（按日期分目录）"""
        today = datetime.now().strftime("%Y%m%d")
        dir_path = self.storage_dir / today
        dir_path.mkdir(exist_ok=True)
        return dir_path / f"{content_hash}.pkl"
    
    def compress_message_history(
        self, 
        messages: List[AnyMessage],
        current_index: Optional[int] = None
    ) -> List[AnyMessage]:
        """
        压缩消息历史
        将距离当前位置较远的工具结果卸载到文件
        """
        if not messages:
            return messages
            
        current_idx = current_index if current_index is not None else len(messages) - 1
        compressed = []
        
        for i, msg in enumerate(messages):
            # 只压缩ToolMessage，且距离当前消息足够远
            if (isinstance(msg, ToolMessage) and 
                (current_idx - i) > self.compress_threshold and
                len(msg.content) > self.min_content_length):
                
                compressed_msg = self._compress_single_message(msg)
                compressed.append(compressed_msg)
                
                if self.on_compress:
                    self.on_compress(msg, compressed_msg)
            else:
                compressed.append(msg)
                
        return compressed
    
    def _compress_single_message(self, msg: ToolMessage) -> ToolMessage:
        """压缩单条工具消息"""
        content = msg.content
        content_hash = self._generate_hash(content)
        
        # 构建元数据
        metadata = {
            "original_length": len(content),
            "compressed_at": datetime.now().isoformat(),
            "tool_call_id": msg.tool_call_id,
            "tool_name": getattr(msg, 'name', 'unknown'),
            "token_estimate": len(content), # 4  # 粗略估算
            'content_hash': content_hash,
        }
        
        # 生成摘要（前100字符）
        summary = content[:100] + "..." if len(content) > 100 else content
        
        # 存储到文件
        storage_path = self._get_storage_path(content_hash)
        self._persist_content(storage_path, {
            "content": content,
            "metadata": metadata,
            "tool_call_id": msg.tool_call_id
        })
        
        # 创建指针
        pointer = ContentPointer(
            content_hash=content_hash,
            file_path=str(storage_path),
            metadata=metadata,
            summary=summary
        )
        
        # 返回带指针的新消息
        return ToolMessage(
            content=pointer.to_message_content(),
            tool_call_id=msg.tool_call_id,
            name=getattr(msg, 'name', None),
            # 保留原始消息的artifact等字段
            artifact=getattr(msg, 'artifact', None)
        )
    
    def _persist_content(self, path: Path, data: Dict):
        """持久化内容到文件"""
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        # 同时更新内存缓存
        self._cache[data['metadata']['content_hash']] = data
    
    def decompress_message_history(
        self, 
        messages: List[AnyMessage],
        selective: bool = False,
        indices: Optional[List[int]] = None
    ) -> List[AnyMessage]:
        """
        解压缩消息历史（完全可逆）
        
        Args:
            selective: 是否选择性解压缩（仅解压指定索引）
            indices: 指定要解压的索引列表
        """
        decompressed = []
        
        for i, msg in enumerate(messages):
            if selective and indices and i not in indices:
                decompressed.append(msg)
                continue
                
            if isinstance(msg, ToolMessage):
                pointer = ContentPointer.from_message_content(msg.content)
                if pointer:
                    decompressed_msg = self._decompress_single_message(msg, pointer)
                    decompressed.append(decompressed_msg)
                    
                    if self.on_decompress:
                        self.on_decompress(msg, decompressed_msg)
                else:
                    decompressed.append(msg)
            else:
                decompressed.append(msg)
                
        return decompressed
    
    def _decompress_single_message(
        self, 
        msg: ToolMessage, 
        pointer: ContentPointer
    ) -> ToolMessage:
        """解压缩单条消息"""
        # 优先从缓存读取
        if pointer.content_hash in self._cache:
            data = self._cache[pointer.content_hash]
        else:
            # 从文件读取
            storage_path = Path(pointer.file_path)
            if not storage_path.exists():
                raise FileNotFoundError(f"Compressed content not found: {pointer.file_path}")
            
            with open(storage_path, 'rb') as f:
                data = pickle.load(f)
            
            # 校验哈希
            current_hash = self._generate_hash(data['content'])
            if current_hash != pointer.content_hash:
                raise ValueError("Content hash mismatch! Data may be corrupted.")
            
            self._cache[pointer.content_hash] = data
        
        # 重建原始消息
        return ToolMessage(
            content=data['content'],
            tool_call_id=msg.tool_call_id,
            name=getattr(msg, 'name', None),
            artifact=getattr(msg, 'artifact', None)
        )
    
    def peek_pointer(self, msg: ToolMessage) -> Optional[Dict]:
        """查看指针信息而不解压（用于调试）"""
        pointer = ContentPointer.from_message_content(msg.content)
        if not pointer:
            return None
        return {
            "summary": pointer.summary,
            "original_length": pointer.metadata.get('original_length'),
            "file_path": pointer.file_path,
            "compressed_at": pointer.metadata.get('compressed_at')
        }

# 初始化
compressor = ReversibleContextCompressor(
    storage_dir="./_data",
    compress_threshold=3,  # 距离当前3条消息以上的工具结果被压缩
    on_compress=lambda orig, comp: print(f"Compressed: {len(orig.content)} -> pointer"),
    on_decompress=lambda comp, orig: print(f"Decompressed: pointer -> {len(orig.content)}")
)

weather_guangzhou = """今天是2026年1月30日，星期五，广州的天气正处在一次天气变化的转折点上。根据广州市气象台发布的信息，今日天气为多云到阴天，有小雨。气温方面，最高气温预计在20℃至23℃之间，最低气温则在14℃至15℃左右。从清晨开始，受东南气流影响，雨雾天气渐趋明显，大部分时间以阴天为主，伴有分散性小雨。风力不大，主要为东风或东北风，风力小于3级。空气湿度较高，普遍在80%以上，早晚时段能见度可能因轻雾或雾而有所下降，出行需注意安全。
展望未来15天的天气趋势，这次阴雨天气只是短暂插曲。明天（1月31日，星期六）将有一股中等强度冷空气抵达广州，带来小雨，偏北风将增大至5-6级，气温开始下降，预计最高气温降至18℃左右。2月1日（周日）将是此次降温过程的气温最低点，最低气温可能只有10℃左右。不过，这次冷空气影响时间较短，从2月2日（周一）起，天气将逐渐转好，以多云到晴天为主，气温也将快速回升。根据15天预报，未来一周多云的天气居多，期间可能还有一次降水过程，但总体气温呈现波动回升的趋势，平均高温在22℃左右，平均低温在13℃左右。
在空气质量方面，今日广州的空气质量整体为“优”。近期广州的空气质量表现良好，以花都区为例，其空气质量已连续七年位居全市前三，PM2.5浓度处于较低水平。不过，在冷空气影响期间，由于北风加大，部分时段空气质量可能转为“良”。
关于今日的穿衣指数，由于气温适中但伴有小雨和较高湿度，体感会有些阴凉。综合多个来源的建议，今日适宜穿着薄外套或衬衫类衣物。考虑到傍晚后气温下降且有雨，外出时最好携带一件防风外套和雨具。对于老人、儿童等体弱人群，可以适当增添衣物以防感冒。未来几天，随着周六冷空气到来，气温下降明显，周六和周日的穿衣指数已调整为“厚毛衣”，需要注意及时添衣保暖。
"""

weather_shenzhen = """今天是2026年1月30日，星期五。根据深圳市气象局（台）发布的海洋气象服务信息，深圳今日天气为“阴天间多云，偶有分散小雨”，气温在17℃至22℃之间，东风风力6-7级，阵风可达10-15公里/小时，能见度为4级，空气湿度较高，在60%至90%之间，预计降雨量约为0.8毫米。这与另一份来源的预报基本一致，该预报也显示今天白天和夜间均为小雨，最高温21℃，最低温16℃。从未来15天的趋势来看，天气将有所起伏。明后天（1月31日、2月1日）预计仍以阴天、多云为主，伴有小雨，气温在12℃至20℃之间波动。展望2月2日至7日，天气将在多云、阴天和晴之间转换，气温总体维持在14℃至24℃的舒适区间，风力普遍较小。需要注意的是，1月29日至31日期间，受新一轮冷空气影响，中东部地区将有降温过程，深圳气温也可能出现小幅波动。
在空气质量方面，根据深圳市生态环境局发布的日报，1月25日（近期数据）深圳整体空气质量为“良”，首要污染物为臭氧（O3），各监测站点指数在47至68之间。结合今日早晨的实时报告，AQI指数为47，空气质量为“优”，未来24小时预计持续良好，适宜开窗通风和进行户外活动。
针对今日的温凉天气，深圳市气象局的健康气象服务给出了具体的穿衣指导。根据穿衣指数分级，今日体感温度预计在15-17℃区间，属于“温凉”（5级）级别。这意味着适宜穿着较薄的羊毛衫、稍厚的长衫、长裤等春秋服装，年老体弱者则建议多加一件长袖外套或夹克衫。此外，由于今日有分散小雨且湿度高，霉变指数为2级（较易发生霉变），建议将抗腐性差的食品存放在通风或低温处。综合来看，今日深圳天气温凉湿润，外出需备好雨具，并注意根据体感适时增添衣物。
"""

# 模拟长对话
messages = [
    HumanMessage(content="查询广州天气"),
    AIMessage(content="", tool_calls=[{"id": "call_1", "name": "weather", "args": {"city": "广州"}}]),
    ToolMessage(content=weather_guangzhou, tool_call_id="call_1"),
    HumanMessage(content="再查深圳"),
    AIMessage(content="", tool_calls=[{"id": "call_2", "name": "weather", "args": {"city": "深圳"}}]),
    ToolMessage(content=weather_shenzhen, tool_call_id="call_2"),
    HumanMessage(content="比较两个城市的湿度"),
]

# 压缩（模拟当前在最新位置）
compressed = compressor.compress_message_history(messages)
print("压缩后消息数:", len(compressed))
# 输出: 压缩后消息数: 7
# 但前两条ToolMessage变成了指针，占用token极少

# 查看指针信息
for i, msg in enumerate(compressed):
    if isinstance(msg, ToolMessage) and msg.content.startswith("[POINTER"):
        info = compressor.peek_pointer(msg)
        print(f"Message {i}: 指针指向 {info['file_path']}, 摘要: {info['summary'][:30]}...")
        msg.pretty_print()
        print(msg.content)

# 需要完整上下文时解压缩（完全无损）
full_context = compressor.decompress_message_history(compressed)
print("解压缩后第一条工具消息长度:", len(full_context[2].content))  # 恢复原始5000字
