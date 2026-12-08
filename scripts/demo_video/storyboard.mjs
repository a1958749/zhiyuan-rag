// Narration for the demo video, keyed by scene and cue. Each string is one sentence: one TTS clip, one caption.
// A cue marked `auto` starts a waiting stretch (the model working) that the editor may speed up to fit its narration.
export const LABELS = {
  s00_title: '片头',
  s01_readme: '结果概览',
  s02_serve: '① 启动服务',
  s03_agent: '② 网页问答 · Agent（A2）',
  s04_r0: '③ 对照 · 单次 RAG（R0）',
  s05_kb: '④ 上传自己的文件建库',
  s06_cli: '⑤ 命令行：建库与问答',
  s07_eval: '⑥ 命令行：评测与报告',
  s08_replay: '⑦ 回放与离线测试',
  s09_results: '⑧ 对照实验与代价',
  s10_end: '片尾',
};

export const NARRATION = {
  s00_title: {
    start: ['大家好，这是 agent-harness 的完整演示。',
            '它是我从零写的一个轻量 Agent 运行时，不依赖 LangChain 这类框架，场景是技术文档问答。'],
  },
  s01_readme: {
    start: ['先看结论。',
            '在 150 道真实的 LangChain 开发者问题上，配置冻结后只跑了一次。',
            '让模型自己决定怎么检索的 Agent，答案要点覆盖率是 0.82，单次 RAG 是 0.65，换另一个模型做第二评审，结论一致。'],
    table: ['下面按实际使用的顺序，完整走一遍。'],
  },
  s02_serve: {
    cmd0: ['第一步，在终端里启动本地服务。API key 只通过环境变量传入，不写进任何文件。'],
    done0: ['服务加载了 4.9 万个文档块的检索索引。检索是一个独立的 MCP 服务进程，Agent 通过 MCP 协议调用它的工具。'],
  },
  s03_agent: {
    start: ['打开浏览器。左边是知识库和历史记录。',
            '输入框下面可以选运行条件：A2 是完整的 Agent，R0 是单次 RAG 基线。'],
    example: ['点一个示例问题：怎么把 FAISS 向量库存到磁盘，以后再加载。'],
    sent: ['Agent 开始工作，时间线实时显示每一步。',
           '模型先调用混合检索，也就是稠密向量加 BM25，返回的文档会列出来；需要细节时，它会用 read evidence 读原文。'],
    done: ['最后一步是 Harness 自己做的引用校验。',
           '答案里的每个引用，都必须是这次运行真正取回过的文档，编造的引用会被打回重写。'],
    cite: ['每个引用都能点开看原文，确认答案确实有出处。'],
  },
  s04_r0: {
    start: ['作为对照，换成单次 RAG，问同一个问题。'],
    sent: ['它只检索一次、装箱、回答一次。'],
    done: ['这一次没有取回保存索引的那段源码，它只能如实回答"证据不足"，没有编造。',
           'Agent 会换个说法接着查，单次 RAG 只有一次机会；它的优点是便宜、快。'],
  },
  s05_kb: {
    start: ['也可以换成自己的文档。'],
    picked: ['选三个 Markdown 文件：发布手册、值班 FAQ 和事故分级，起名 team-ops，点建库。'],
    built: ['文件在本机切块、建索引，一两秒就好。新索引就绪后才切换，标题和提示词里的领域也跟着变了。'],
    ask: ['问一个要跨两份文档才能答全的问题：谁可以批准生产回滚？回滚命令是什么？'],
    sent: ['换到新库上，Agent 同样先检索、再读原文，最后过引用校验。'],
    done: ['审批人来自值班 FAQ，回滚命令来自发布手册，每一处都标了出处。'],
    cite: ['点开引用，就是刚上传的文件。'],
    back: ['随时可以切回评测语料。'],
  },
  s06_cli: {
    cmd0: ['同样的事在命令行里也能做。ingest 把一个文件夹建成知识库。'],
    cmd1: ['ask 加上 index 参数，就在这个库上问答。',
           '命令行同样会打印每一步：调用了哪些工具，取回了哪些文档，引用校验是否通过。'],
  },
  s07_eval: {
    cmd0: ['评测也是一条命令。这里只跑 3 道开发题演示流程。',
           '每道题同时跑单次 RAG 和 Agent，两个评审分别打分，最后生成配对比较报告。'],
    cmd1: ['这是正式的评测报告：先在 53 道开发题上调参，冻结配置、记下指纹，再在 150 道留出题上只跑一次。'],
  },
  s08_replay: {
    cmd0: ['每次运行都会写一份 JSONL 格式的 trace，可以离线、确定性地回放，重放结果和原始运行完全一致。'],
    cmd1: ['项目有 114 个离线测试，包括真实的 MCP 子进程，不花接口费，二十几秒就能跑完。'],
  },
  s09_results: {
    start: ['最后看对照实验。',
            '给单次 RAG 和 Agent 差不多的阅读量，Agent 仍然高 0.10，说明提升不只是因为读得多。'],
    d0: ['我还按源码复现了 DocsGPT 的原生 RAG。它比我的单次 RAG 高，因为允许用模型自身知识兜底，三分之一的答案没有引用。',
         'Agent 在保留引用校验的前提下，仍然比它高 0.08。'],
    cost: ['代价是 token 大约 3.8 倍；上下文压缩能省 26% 的 token，质量没有可测的下降。',
           '失败分析和限制都写在文档里。'],
  },
  s10_end: {
    start: ['谢谢观看。', '代码、评测数据和失败分析都在仓库里。'],
  },
};

export const AUTO_CUES = new Set(['sent']);   // waiting for the model: may be sped up

export function lines() {
  const out = [];
  for (const [scene, cues] of Object.entries(NARRATION)) {
    for (const [cue, sentences] of Object.entries(cues)) {
      sentences.forEach((text, i) => out.push({ id: `${scene}__${cue}__${i}`, scene, cue, text }));
    }
  }
  return out;
}
