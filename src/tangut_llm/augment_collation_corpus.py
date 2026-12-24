"""
Augment Open-Safe Tangut LLM Datasets (`tangut-llm/data/`) and optional MLX Chat SFT
with 4-Language Philological Collation Data from
《佛說守護大千國土經・護國三寶偈／守護大千國吉祥頌》 (huguosanbaoji_collation.json).

Generates:
  - CPT documents (4-language section blocks + 15 cross-linguistic collation treatises)
  - Multi-task SFT examples:
      1. `leipzig_gloss` (strict GX2024.11 + Yue Ji 1-to-1 glossing for 7-syl & 9-syl Tangut)
      2. `multilingual_collation` (Tangut <-> Tibetan <-> Sanskrit <-> Chinese collation)
      3. `tangut_9_vs_7_collation` (9-syllable liturgical vs 7-syllable sutra witness comparison)
      4. `collation_philology_qa` (grammatical, textual-critical & NW phonology reasoning)
  - RLVR prompts with deterministic verifier metadata (for `leipzig_gloss`)

Idempotent: removes prior `huguosanbaoji_*` rows before appending fresh rows, and
never modifies `tangut_bench.jsonl` so held-out benchmark comparability is preserved.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

SYSTEM_PROMPT = (
    "You are Vyutpatti-Tangut, an open-source philological language model specialized in "
    "Tangut (西夏語 / Xixia) historical linguistics, GX2024.11 & Gong Hwang-cherng phonology, "
    "Wenhai (《文海》) rhyme classification, Leipzig interlinear glossing, Universal Dependencies "
    "syntax, and cross-linguistic Buddhist textual collation (Tangut, Classical Chinese, "
    "Classical Tibetan, Sanskrit, and English)."
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

COLLATION_QA_PAIRS: List[Tuple[str, str, str]] = [
    (
        "西夏《五部經》（Pañcarakṣā）的經典排列順序與印藏及元刊本有何差異？〈護國三寶偈〉在西夏出土文獻中有哪兩種版本體系？",
        "1. **《五部經》排列次序反映國家佛教意識形態**：印藏傳統及元刊本《五部經》皆以《大隨求陀羅尼經》居首；惟西夏時期尤重「護國」，特將《守護大千國土經》置於五部之首（次為《大孔雀明王經》《大寒林經》《大隨求陀羅尼經》《大真言隨持經》）。\n"
        "2. **國家課誦法本結構**：據《天盛令》，番羌童與漢童必修經頌皆包含《聖佛母》（藏傳《心經》）與《守護國吉祥頌》，此編排與俄藏 Инв.№817 及英藏 Or.12380/2474 殘片吻合。\n"
        "3. **兩大西夏文體系**：(a) **單行九字本**（《守護大千國吉祥頌》，殘存第 1–9、14–16 頌），與藏文九音節偈頌及黑水城漢譯本關係最緊密；(b) **經中七字本**（自《五部經》經文摘出，全 42 頌完整），體系上與北宋施護譯《佛說守護大千國土經》（T0999）存在互參痕跡。",
        "transmission",
    ),
    (
        "在夏、藏、漢、梵四語佛典對勘中，西夏字「𘞌」（rźər¹）冠於動詞前（如 𘞌𘏒𘎪、𘞌𘀼𘎪、𘞌𗁦𗡙）應如何理解？為何黑水城漢譯本常譯作「親」「實」「真實」？",
        "此乃夏藏漢佛典對譯中典型的**前綴對應與「虛詞實化」規律**：\n"
        "- 梵語動詞前綴 `pra-`（如 *prabhāvitaḥ*、*prakāśitaṃ*、*praśastāḥ*）在古典藏譯中固定對譯為 `རབ་ཏུ་` / `རབ་`。\n"
        "- 西夏譯師機械比附藏文 `རབ་ཏུ་`，以「𘞌」（`rźər¹`，本義「實、真」）作為對應動詞前綴（例如第 4 頌 𘞌𘏒𘎪 ↔ `རབ་ཏུ་ཕྱེ`，第 7 頌 𘞌𘀼𘎪 ↔ `རབ་བསྟན་`，第 10 頌 𘞌𗁦𗡙 ↔ `རབ་བསྔགས་`）。\n"
        "- 轉譯至黑水城漢譯本時，因漢語缺乏對等的構詞前綴卻又力求逐字對應，遂將原本虛化的前綴 𘞌 強制「實化」為實義副詞「親」「實」「真實」（如「親演說」「真實說」「實堪讚」）。因此在進行西夏文萊比錫標註時，不應一概視為實詞副詞，而須標明其 `pra-`／`རབ་ཏུ་` 前綴來源。",
        "pra_bleaching",
    ),
    (
        "如何從《護國三寶偈》的夏藏漢對勘證明黑水城漢譯本並非直接譯自藏文，而是經由西夏文本中介（或深受西夏本牽引）？請列舉核心語言學證據。",
        "《護國三寶偈》中有五組極具說服力的**由藏 → 夏 → 漢**翻譯方向診斷證據：\n"
        "1. **受事名物化 𗦇（lli̱w²）鏡像誤讀（第 7 頌）**：藏文 `གང་འདོད་`（關係代詞 `gang` + 欲 =「凡所希求者」）夏譯地道地以受事名物化後綴 𗦇（`-NMLZ`）譯作 `𗩾𗨁𗑩𗦇`（最上所求）；漢本誤將 𗦇 讀作必行／願望標記並鏡像倒置為動賓結構「為求無上」。\n"
        "2. **「智者」誤為「能仁」（第 4 頌）**：藏文 `ཤེས་པས་`（智者）夏譯 `𘄡𗇋`（智者），漢本譯作「能仁」（因西夏「智」字兼譯漢語「賢良／能人」，且「釋迦牟尼」已由 `ཤཱཀྱ་ཐུབ་` / `𗷅𗡝𗚛𗐱` 完整音譯，故「能仁」必係由夏及漢之產物）。\n"
        "3. **「最上宮」機械對字（第 1 頌）**：藏文 `མཐོ་རིས་`（天界）夏譯 `𗨁𗎭`（上位／上宮），漢本逐字對譯為「最上宮」。\n"
        "4. **方式連動 𗖵 誤譯因果「故」（第 14 頌）**：藏文同時伴隨連動詞 `ཞིང་` 夏九字本以方式工具格 `𗖵` 對譯，漢本則機械譯為「故」；又如第 2、5、8 頌夏九字本獨有成語 `𘓊𗅋𘟣`（少不有），漢本一律對譯為「無少分」（藏本僅作 `མེད`）。\n"
        "5. **連動分句誤併為定語（第 15 頌）與同音訛字（第 30 頌）**：夏文 `𗤼𗰞𗑠𗈜，𘍞𗘺𘕥`（離暗［而］證涅槃）漢本不斷句而誤作「離垢之涅槃」；夏 `𗠁𘏐𘈷`（勝勢子）漢本訛作同音「勝誓子」。",
        "directionality",
    ),
    (
        "請分析《護國三寶偈》第 5 頌西夏文「𗘺𗑗𗼫𗿧𗃲𗈐𗒘」與第 1 頌「𗨁𗎭𗅁𘟣𗠁𘍳𘏨」中，西夏語修飾語前後置及無標記關係從句的句法結構。",
        "這兩句展現了西夏語名詞組修飾結構的兩大核心規則：\n"
        "1. **前置與後置修飾語之層級分工（第 5 頌 `𗘺𗑗𗼫𗿧𗃲𗈐𗒘`）**：中心詞為 `𗼫𗿧`（甘露）。前置修飾語 `𗘺𗑗`（寂靜）與中心詞結合最緊密，先構成複合名詞「寂靜甘露」；後置修飾語 `𗃲𗈐`（無為）與 `𗒘`（真實）則作真正的限定修飾語，逐層外包，層級結構為 `［真實的［無為的［寂靜甘露］］］`，精確對應藏文 `བདུད་རྩི་ ཞི་བ་ འདུས་བྱས་མ་ཡིན་པ`。\n"
        "2. **無標記前置關係從句（第 1 頌 `𗨁𗎭𗅁𘟣𗠁𘍳𘏨`）**：動詞 `𘟣`（存在）置於名詞 `𗠁𘍳𘏨`（殊勝寶）之前，並非破壞 SOV 語序，而是西夏語無標記前置關係從句（不似藏漢須加屬格／「的」），即 `［𗨁𗎭𗅁𘟣］𗠁𘍳𘏨` =「存於上宮（諸天界）內［之］殊勝寶」。同類結構亦見第 21 頌 `［𗧓𗜈𘟂］𗤶`（作為我執［之］心）。",
        "modifier_syntax",
    ),
    (
        "請解釋《護國三寶偈》第 8 頌藏文德格版「མིག་གཉིས་」與納塘／拉薩版「མི་གཉིས་」的異文對勘意義，以及西夏文「𗅋𗍫𗵒𘗁𘊛𗵘𗐗」中「𘊛」（dzoh¹）的句法功能。",
        "1. **藏文甘珠爾底本系譜對勘**：梵本作 *vajropamenādvayamārgadarśinā*（觀見如金剛般之不二道），西夏九字本與七字本皆作 `𗅋𗍫`（`mi¹ nnə¹`，不二）。德格等晚近校本因見下文動詞 `མཐོང་`（見），誤將 `མི་`（不）臆改為 `མིག་`（眼），變成「兩眼見道」；唯納塘版（`སྣར་ཐང`）與拉薩版（`ཞོལ`）保存正字 `མི་གཉིས་`（不二）。這證明西夏譯師所據藏文底本更接近古納塘／拉薩系統，而非德格版。\n"
        "2. **西夏文 `𘊛`（`dzoh¹`）的後置動詞用法**：`𘊛` 作介詞「譬如」時前置（如句首 `𘊛𗍊` 對應藏 `ཇི་ལྟར་`），但作動詞「像⋯⋯一樣（to be like）」時**後置**於所比喻對象之後並構成前置定語從句。故 `𗅋𗍫𗵒𘗁𘊛𗵘` 的結構為 `［𗅋𗍫（不二的）［𗵒𘗁𘊛（像金剛一樣的）］𗵘（道）］`，`𘊛` 精確對應藏文 `ལྟ་བུ་`。",
        "witness_dzoh",
    ),
    (
        "黑水城漢譯《護國三寶偈》將 Gautama（གཽ་ཏ་མ་）譯為「牛怛麻」（第 14 頌），將「施處」寫為「是處」（第 11 頌），從唐宋西北方音與漢藏對音角度應如何考釋？",
        "這兩處異譯皆深植於唐宋河西與敦煌西北方音音系：\n"
        "1. **「牛怛麻」與西北方音疑母塞化（*ŋ- > g-）**：據余柯君（2022）及敦煌藏文對音材料（如《于闐阿羅漢授記》藏文 `'ge'u to shan` / `'gI'u to shan` 對漢文「牛頭山寺」*Gośīrṣa*，以及法成漢姓「吳」對 `'gos`），唐中後期長安及西北方言牙音演變為「見 k、溪 kh、群 gh、疑 g」新格局，疑母字「牛」讀塞音起首，藏文以 `'g` 精確對譯疑母。因此「牛怛麻」合於西北方音對 *Gautama*（`གཽ་ཏ་མ་`）的正常音譯（西夏七字本亦以 `𗁝` `giw¹` 對 `gau-`），不可僅憑此單字循環論證漢譯必出自西夏文。\n"
        "2. **「是處」與「施處」清濁混寫（聽譯異文）**：藏文 `སྦྱིན་པའི་གནས་`（*dakṣiṇīya*）與西夏文 `𘈈𘏚` 皆義「施處（應供養處）」。檢《吐蕃敦煌漢藏對音字彙》（pp. 50–51），「施」（書支開三平 *ɕie）與「是」（禪紙開三上 *ʑie）在藏文對音中同樣寫作 `ཤི / ཞི / ཤེ`，僅清濁齦顎擦音 `/ɕ/` vs `/ʑ/` 之別且混寫頻繁，故「是處」當為口授聽譯所致之同音／近音異文（同類西夏文聽寫異文亦見第 15 頌九字本 `𘒣` `da̱h²`「言語」vs 七字本 `𘅣` `da̱h²`「事」）。",
        "nw_phonology",
    ),
    (
        "請總結西夏語在《護國三寶偈》中對譯古典藏語下列四種語法構式的對應規律：(1) 讓步句 `V + ནའང་`；(2) 不可能句 `V + དུ་མེད་པ་`；(3) 願望句 `ཤོག / གྱུར་ཅིག`；(4) 名物化主語從句 `V + པ་`。",
        "四組夏藏核心語法構式對應規律如下：\n"
        "1. **讓步構式（`V + ནའང་` ↔ `𗏺 + V + 𘂆`）**：西夏語以第二系列趨向前綴 `𗏺`（`rer²`，`DIR2-`）+ 動詞詞幹 + 讓步助詞 `𘂆`（`tsə¹`，`CONC`）表「縱使 V 亦⋯⋯」（如第 21 頌 `𗤺𗳒 𗏺𘃡𘂆 𗅋𗱚`「縱使偶然造作亦不覆藏」↔ `བློ་བུར་བྱས་ནའང་འཆབ་པར་མི་བྱེད་`；同時形容詞 `𗤺` + 工具格 `𗳒` 構成方式副詞）。\n"
        "2. **不可能構式（`V + དུ་མེད་པ་` ↔ `V + 𘏚 + 𗤋`）**：動詞 + 處所名物化後綴 `𘏚`（`tih²`，`-NMLZ`）+ 否定存在動詞 `𗤋`（`me¹`，`NEG.EX`）構成「不可 V／無從 V」（如第 29 頌 `𗨎𘏚𗤋`「不可計數」↔ `བགྲང་དུ་མེད་པ་`；第 30 頌 `𘈨𗖢𘏚𗤋`「不可指陳」↔ `བསྟན་དུ་མེད་པ་`）。\n"
        "3. **願望祈禱式（`ཤོག / གྱུར་ཅིག` ↔ `DIR2-`）**：以第二系列願望趨向前綴 `𘗐`（`de²-`）、`𗭊`（`ye¹-`）、`𗏺`（`rer²-`）標記願望式（如 `𘗐𗗲𗴴`「願安樂」↔ `དགེ་བར་ཤོག`、`𘗐𗧐𗇘`「願解脫」↔ `ཐར་གྱུར་ཅིག`、`𗭊𗄈`「願起」↔ `བྱེད་ཤོག`、`𗏺𗹢𗭍`「願修行」↔ `སྤྱོད་པར་ཤོག`）。\n"
        "4. **主語從句名物化（`V + པ་` ↔ `V + 𗫂`）**：西夏話題標記 `𗫂`（`ta¹`，`TOP`）在九字本中直接承擔藏語 `པ་` 的名物化功能，如第 2、5、8 頌 `𘜄𗫂 𘓊𗅋𘟣`（與之等同者，少分亦無）↔ `མཚུངས་པ་（གང་ཡང་）མེད`。",
        "grammar_correspondences",
    ),
    (
        "在《護國三寶偈》中，西夏文如何區分「甘露」「等持」「無為」「天」等佛教術語？第 10 頌漢本「實堪讚」與西夏文「𘞌𗁦𗡙」又有何詞源與對譯關聯？",
        "1. **甘露（*amṛta* / `བདུད་རྩི་`）**：西夏文作 `𗼫𗩜`（藥-醫治，第 4 頌九字本，七字本省作 `𗩜`）或 `𗼫𗿧`（藥-藥膏，第 5、15 頌），另有音近通寫 `𗢞𗩨`（魔-色，因 `𗩨` 與 `𗿧` 同音 `tsə̱h¹`）。\n"
        "2. **等持（*samādhi* / `ཏིང་འཛིན་`）vs 等同**：西夏文承漢譯佛典意譯作 `𗳦𗧯`（平等-持有），與動詞「等同」`𘜄`（`rŋwi̱r¹`）及複合動詞「相匹敵」`𘜄𘎆`（`𘎆` 本義「彼此、相互」，非「幫助」）嚴格區分。\n"
        "3. **無為（*asaṃskṛta*）**：作 `𗃲𗈐`（做為-無）；`𗈐`（`mə̱h¹`）單用亦表「無、失落於」，故第 11 頌漢本將 `𘜄𘎆𗈐` 機械對譯作「無為」。\n"
        "4. **兩種「天」**：`𘓱`（`ŋwə̱¹`）具皇天、神聖之天義（如第 2 頌 `𘓱𘂤𘓱`「天中天」）；`𗹦`（`mə̱¹`）側重天空及泛稱人天（如第 33、35、37 頌 `𘓐𗹦`「人天」）。\n"
        "5. **「實堪讚」與 `𘞌𗁦𗡙`**：藏文 `རབ་བསྔགས་`（*praśasta*）夏譯 `𘞌`（`pra-`）+ `𗁦`（高舉／推崇）+ `𗡙`（讚頌）；漢本譯「實堪讚」，據 Schuessler《ABC Etymological Dictionary of Old Chinese》（p. 330），「堪」（OCM `*khêm`）本義承受、勝任、堪當，於此對應 `𗁦` 的「值得被高舉讚揚（extol）」之義。",
        "buddhist_lexicon",
    ),
]


def make_chat(user_msg: str, assistant_msg: str, task: str, source: str) -> Dict[str, Any]:
    return {
        "task": task,
        "source": source,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ],
    }


def build_hgsbj_datasets(collation_path: Path, seed: int = 42) -> Dict[str, Any]:
    data = json.loads(collation_path.read_text(encoding="utf-8"))
    meta = data["metadata"]
    units = data["units"]

    cpt_docs: List[Dict[str, Any]] = []
    sft_items: List[Dict[str, Any]] = []
    rlvr_items: List[Dict[str, Any]] = []

    # 1. CPT: Group stanzas by section (every 4 stanzas) + full philological treatises
    cpt_docs.append({
        "source": "huguosanbaoji_collation",
        "text": f"【梵藏夏漢佛典對勘導論】{meta['title']}\n{meta['edition_notes']}",
    })
    for i in range(0, len(units), 4):
        blk = units[i : i + 4]
        lines = [f"【{meta['short_title']}四語對勘 · {blk[0]['section']}】"]
        for u in blk:
            lines.append(f"第 {u['index']} 頌：")
            lines.append(f"梵文：{u['sanskrit']}")
            lines.append(f"藏文：{u['tibetan']['text']}")
            if u.get("tangut_9"):
                lines.append(f"西夏九字本：{u['tangut_9']['text']}\n{u['tangut_9']['gloss']['markdown']}")
            lines.append(f"西夏七字本：{u['tangut_7']['text']}\n{u['tangut_7']['gloss']['markdown']}")
            lines.append(f"漢文：{u['chinese']}")
            lines.append(f"對勘札記：{u['notes']}")
        cpt_docs.append({"source": "huguosanbaoji_collation", "text": "\n".join(lines)})

    for q, a, tag in COLLATION_QA_PAIRS:
        cpt_docs.append({
            "source": "huguosanbaoji_kb",
            "text": f"【夏藏漢佛典對勘知識 · {tag}】\n問：{q}\n答：{a}",
        })

    # 2. SFT & RLVR from unique Tangut witnesses (deduplicate repeated refrains cleanly)
    seen_ex = set()
    for u in units:
        idx = u["index"]
        for wlabel, wobj in [("九字本", u.get("tangut_9")), ("七字本", u["tangut_7"])]:
            if not wobj:
                continue
            ex = wobj["text"]
            if ex in seen_ex:
                continue
            seen_ex.add(ex)
            g = wobj["gloss"]
            gla = [t["gla"] for t in g["tokens"]]
            glc = [t["glc"] for t in g["tokens"]]

            # Task A: Leipzig Glossing
            q_gloss = (
                f"請對《佛說守護大千國土經・護國三寶偈》（{wlabel}，第 {idx} 頌）以下西夏語偈句進行分詞、"
                f"GX2024.11 擬音與嚴格 1 對 1 Yue Ji 標準萊比錫逐詞標註：\n{ex}"
            )
            sft_items.append(make_chat(q_gloss, g["markdown"], "leipzig_gloss", "huguosanbaoji_collation"))
            rlvr_items.append({
                "task": "leipzig_gloss",
                "source": "huguosanbaoji_collation",
                "prompt": q_gloss + "\n請先在 <think>...</think> 中推導分詞、構詞與 GX2024.11 擬音，再輸出標準 ```gloss 區塊。",
                "verifier_meta": {"ex": "".join(gla), "gla": gla, "glc": glc},
            })

            # Task B: 4-Language Collation (Tangut -> Tib/Skt/Zh + philological notes)
            q_col = (
                f"請將以下《護國三寶偈》（{wlabel}）西夏文句與古典藏文、梵文及黑水城漢譯本進行四語對勘，並簡析關鍵夏藏漢語言對應：\n{ex}"
            )
            a_col = (
                f"**四語平行對勘（第 {idx} 頌 · {wlabel}）**\n"
                f"- 西夏文：{ex}\n"
                f"- 古典藏文：{u['tibetan']['text']}\n"
                f"- 梵文：{u['sanskrit']}\n"
                f"- 黑水城漢譯：{u['chinese']}\n"
                f"- 句意譯文：{g['ft']}\n"
                f"- 夏藏漢對勘解析：{u['notes']}"
            )
            sft_items.append(make_chat(q_col, a_col, "multilingual_collation", "huguosanbaoji_collation"))

        # Task C: Tibetan + Chinese -> Tangut collation & syntactic correspondence
        if u["index"] not in {6, 9, 19, 22, 25, 28, 31, 34, 36, 38}:
            q_rev = (
                f"請根據以下《佛說守護大千國土經・護國三寶偈》第 {idx} 頌的古典藏文與黑水城漢譯本，"
                f"給出對應的西夏文（並說明九字本／七字本差異與夏藏漢語法對譯特徵）：\n"
                f"藏文：{u['tibetan']['text']}\n漢文：{u['chinese']}"
            )
            t9_line = f"- 西夏九字本：{u['tangut_9']['text']}\n" if u.get("tangut_9") else ""
            a_rev = (
                f"{t9_line}"
                f"- 西夏七字本：{u['tangut_7']['text']}\n"
                f"- 梵文對應：{u['sanskrit']}\n"
                f"- 西夏文逐詞標註：\n{u['tangut_7']['gloss']['markdown']}\n"
                f"- 對勘要點：{u['notes']}"
            )
            sft_items.append(make_chat(q_rev, a_rev, "multilingual_collation", "huguosanbaoji_collation"))

        # Task D: Explicit 9-syl vs 7-syl witness comparison
        if u.get("tangut_9") and u["index"] not in {6}:
            t9 = u["tangut_9"]
            t7 = u["tangut_7"]
            q_cmp = (
                f"請比較《護國三寶偈》第 {idx} 頌西夏單行九字本與經中七字本的用字與虛詞差異，並對照藏文說明翻譯特徵：\n"
                f"九字本：{t9['text']}\n七字本：{t7['text']}\n藏文：{u['tibetan']['text']}"
            )
            a_cmp = (
                f"**九字本逐詞分析**：\n{t9['gloss']['markdown']}\n\n"
                f"**七字本逐詞分析**：\n{t7['gloss']['markdown']}\n\n"
                f"**版本與夏藏漢對勘解析**：\n{u['notes']}"
            )
            sft_items.append(make_chat(q_cmp, a_cmp, "tangut_9_vs_7_collation", "huguosanbaoji_collation"))

    # Task E: Deep Philological & Collation Knowledge QA
    for q, a, _ in COLLATION_QA_PAIRS:
        sft_items.append(make_chat(q, a, "collation_philology_qa", "huguosanbaoji_kb"))

    rng = random.Random(seed)
    rng.shuffle(sft_items)
    n_val = max(8, int(round(len(sft_items) * 0.10)))
    return {
        "cpt": cpt_docs,
        "sft_train": sft_items[n_val:],
        "sft_valid": sft_items[:n_val],
        "rlvr": rlvr_items,
    }


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def update_tangut_llm_data(data_dir: Path) -> Dict[str, Any]:
    collation_path = data_dir / "huguosanbaoji_collation.json"
    ds = build_hgsbj_datasets(collation_path)

    def upsert_jsonl(filename: str, new_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        p = data_dir / filename
        existing = [
            r for r in read_jsonl(p)
            if not str(r.get("source", "")).startswith("huguosanbaoji_")
        ]
        merged = existing + new_rows
        write_jsonl(p, merged)
        return merged

    cpt_all = upsert_jsonl("open_cpt.jsonl", ds["cpt"])
    sft_tr_all = upsert_jsonl("open_sft_train.jsonl", ds["sft_train"])
    sft_va_all = upsert_jsonl("open_sft_valid.jsonl", ds["sft_valid"])
    rlvr_all = upsert_jsonl("open_rlvr_prompts.jsonl", ds["rlvr"])

    manifest_path = data_dir / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["version"] = "vyutpatti-tangut-open-corpus-v1.1-huguosanbaoji"
    manifest["cpt"]["documents"] = len(cpt_all)
    manifest["cpt"]["total_chars"] = sum(len(d.get("text", "")) for d in cpt_all)
    manifest["cpt"]["by_source"] = dict(Counter(d.get("source", "unknown") for d in cpt_all))
    manifest["sft"]["train_examples"] = len(sft_tr_all)
    manifest["sft"]["valid_examples"] = len(sft_va_all)
    manifest["sft"]["by_task"] = dict(Counter(d.get("task", "unknown") for d in sft_tr_all))
    manifest["rlvr"]["prompts"] = len(rlvr_all)
    manifest["rlvr"]["by_task"] = dict(Counter(d.get("task", "unknown") for d in rlvr_all))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "added_cpt": len(ds["cpt"]),
        "added_sft_train": len(ds["sft_train"]),
        "added_sft_valid": len(ds["sft_valid"]),
        "added_rlvr": len(ds["rlvr"]),
        "totals": {
            "cpt": len(cpt_all),
            "sft_train": len(sft_tr_all),
            "sft_valid": len(sft_va_all),
            "rlvr": len(rlvr_all),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Augment tangut-llm open datasets with Huguo Sanbao Ji collation.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = ap.parse_args()
    res = update_tangut_llm_data(args.data_dir)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
