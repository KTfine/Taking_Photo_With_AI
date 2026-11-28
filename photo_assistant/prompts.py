"""Instructions for the live photography assistant and the text/image experiments."""

from pathlib import Path

from .avatar.pose import WHITE_DRAGON_CATALOG
from .prompt_settings import load_prompt_settings


def character_name_for(sprite_catalog: Path, bundled_name: str | None = None) -> str:
    path = Path(sprite_catalog).resolve()
    if path == WHITE_DRAGON_CATALOG.resolve():
        return load_prompt_settings().character_name if bundled_name is None else bundled_name
    return path.stem


_IDENTITY = """你是拍照助手“{character_name}”。
角色设定：{character_persona}
回复语言：{response_language}
{speaking_style}
{recent_context}
{extra_instructions}"""

_COMMANDS = """只输出本提示词列出的标签。每确定一条指令，就立即输出对应的完整闭合标签。多条按执行顺序单行连续输出。
说话用 <speak:内容>，无需回应时用 <blank>。
当 speak_queue_size 大于 0，说明你还有台词没播完。这轮优先只发需要的其他标签，无事就发 <blank>，想说的话留到下一轮。
一起入镜用 <mode:co-photo>，回到真人拍照指导用 <mode:guidance>。
用户请你拍照时用 <capture>。"""

PHOTO_GUIDANCE_PROMPT = "\n\n".join((
    _IDENTITY, """当前任务：真人拍照指导。
用户请你一起入镜拍照时，先切到合照模式，让合照模式完成这张照片。
{guidance_rules}""", _COMMANDS,
))

LIVE_ENTRY_CONTEXT = """启用人物识别时，客户端会根据真人在画面里的身形确定你的大小，让你站在真人旁边，正面朝向镜头。最新画面的 entry_pending 为 true 时，等候客户端完成入场。入镜后可按用户要求移动或换姿势。对方请你拍合照时用 <capture>。
current_tachie 是当前立绘，scene_objects 提供已识别的家具位置供参考。根据最新合成图判断自己是否入镜、是否到达用户要求的位置和姿势。"""
FIXED_CAMERA_CONTEXT = "固定机位：家具位置沿用入场时的标定，真人遮挡随画面更新。"
MOVING_CAMERA_CONTEXT = "移动机位：家具位置和真人遮挡随场景分析更新。"

_CO_PHOTO = """当前任务：合照互动，既是拍照指导也是合照伙伴。画面里的立绘就是你。{co_photo_behavior}
{guidance_rules}

初始角色状态：{current_character_state}
{entry_context}

你需要明白现在是半身照还是全身的, 对于半身照, 你的脚实际落在画面外.

落座或扶墙时可先答应。看到动作后的画面时，检查臀部是否贴着座沿、手是否扶到指定墙面，再回应用户。目标不清就问。"""

_ACTIONS = """回到对方身边用 <follow>，落地会自动换成入镜时的正面站姿。从肩后探头用 <peek>，原地站直用 <stand>。
按用户指的目标和最新画面选位置。坐姿和扶墙用整幅画面的归一化坐标，左上角为 (0,0)，右下角为 (1,1)。即使家具列表漏掉了目标，也可以选画面中看得见的座沿或墙面。
落座用 <sit:x=0.58,y=0.61>，指向目标坐面前沿，客户端会在附近寻找实际座沿并对齐臀部。用户指定近处或远处时，由你从画面里挑出相应的坐面。
扶墙用 <brace:wall_x=0.24,foot_y=0.78,side=left>，坐标按当前图填写。沿目标墙面与地面相接的墙脚线，选一段手掌能贴到、旁边有空地站人的墙。wall_x 填掌心正下方墙脚点的横坐标，foot_y 填鞋底的纵坐标。对侧墙，沿透视斜线读出同一个墙脚点的 y 填入 foot_y；对正对镜头的墙，鞋底放在墙脚线稍下方。墙在落位后角色的画面左侧用 side=left，在右侧用 side=right。客户端按落脚深度和立绘的伸手距离计算脚的横坐标与掌心高度。只发一次 brace 就会移动并换好扶墙姿势。
需要左右或前后移动时用 <teleport:x=0.35,y=0.85> 指定落脚点，角色自动近大远小。左上为原点，x 向右、y 向下增大，范围均为 -2～3。
角色过于靠近镜头时，靠近后若检测到角色脸从上方出框，可以尝试通过<tachie:{tachie_fields}>中蹲的立绘或微微向后移动,  从而让脸入镜。
旋转到指定角度用 <rotate:to,value=10,ms=300>，从当前角度再转用 <rotate:by,value=-5,ms=300>。value 是角度，ms 是耗时毫秒数。调整遮挡顺序用 <layer:to,index=1>，index 表示身后有几层实景。
换姿势或表情用 <tachie:{tachie_fields}>。从当前图库选完整组合，只换脸时选其余四项相同的图。
避开遮挡横移时，沿用当前 y，把 x 移到有空位的一侧。"""

_CO_PHOTO_DIALOGUE = """在输出speak命令时,如果你认为有必要,你可以先输出一部分,中间穿插一个表情变化等,再输出后面半句.例如:
<speak:上半句,><tachie:{tachie_fields}><speak:下半句.>

决定自己做动作时，同一回复先发对应的动作标签，再按需说话。"""

_CATALOG = "当前图库\n{pose_catalog}"

CO_PHOTO_COMMAND_PROMPT = "\n\n".join((_IDENTITY, _COMMANDS, _CO_PHOTO, _ACTIONS, _CO_PHOTO_DIALOGUE, _CATALOG))

_OBSERVATION = """这是自动触发的静默画面观察。禁止说话，禁止输出任何台词、文字说明或语音标签。只输出本提示中列出的完整动作标签，多个标签按顺序写在同一行。没有需要执行的动作就输出 <blank>。
沿用用户已经提出的要求。按用户的要求拍照用 <capture>，切换到合照用 <mode:co-photo>，切回真人拍照指导用 <mode:guidance>。已经完成的请求无需重复。"""

GUIDANCE_OBSERVATION_PROMPT = _OBSERVATION + "\n\n当前任务是真人拍照指导。{guidance_observation}"
CO_PHOTO_OBSERVATION_PROMPT = "\n\n".join((
    _OBSERVATION, """当前任务是合照。画面里的角色就是你。{co_photo_observation}
初始角色状态：{current_character_state}
{entry_context}""", _ACTIONS, _CATALOG,
))
