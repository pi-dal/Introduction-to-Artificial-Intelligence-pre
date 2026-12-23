---
theme: seriph
title: 不染色识别活细胞有丝分裂周期
date: 2026-12-23
slug: Label-Free-Cell-Cycle
info: |
  从实验五 CNN 出发：跨模态师生蒸馏与虚拟荧光染色实现零染色活细胞周期识别
  成员：李冠烨 · 许辰楠 · 邢艺瀚
colorSchema: light
aspectRatio: 16/9
canvasWidth: 980
transition: slide-left
lineNumbers: false
layout: default
---

<div class="grid grid-cols-[1.24fr_0.96fr] gap-8 items-center h-full text-left">
  <div class="flex flex-col gap-5 items-start text-left">
    <h1 class="!text-[2.4rem] !leading-[1.2] !my-0">不染色识别活细胞<br />有丝分裂周期</h1>
    <p class="!text-[15px] !text-[#4B5B52] !my-0 leading-relaxed max-w-[490px]">从实验五的 3 层 CNN 与交叉熵出发，针对 3.2 万张活细胞显微照里“样本极度不均”和“荧光染色伤细胞”两个难题，用环形打分、跨模态师生蒸馏与虚拟荧光染色，让模型上线后<b>只靠自然光就能认准 7 个分裂阶段</b>，并做成可实时拖图测试的网页工作台。</p>
    <div class="pt-4 mt-1 w-full border-t border-[#DDE5E0] flex flex-col gap-1.5 text-xs font-mono text-[#5D6E65]">
      <div class="flex flex-wrap gap-x-5 gap-y-1">
        <span class="font-semibold text-[#18201B]">李冠烨 · 许辰楠 · 邢艺瀚</span>
        <span>PyTorch / FastAPI / Vue 3</span>
        <span>BBBC048</span>
      </div>
      <a href="https://github.com/pi-dal/Introduction-to-Artificial-Intelligence-pre" target="_blank" class="text-[11px] text-[#256B4B] hover:underline !border-none">
        github.com/pi-dal/Introduction-to-Artificial-Intelligence-pre
      </a>
    </div>
  </div>
  <div class="flex items-center justify-center">
    <MitoticCycleDiagram />
  </div>
</div>

<!--
⏱️ 0:00–0:25（25 秒）
大家好，我们小组是李冠烨、许辰楠、邢艺瀚。
实验五里大家刚写过识别猫狗汽车的 3 层 CNN 和 AlexNet。今天分享我们怎么从这个起点出发，解决一个生物显微难题：训练时借用染色照片教学，上线后彻底去掉有光毒性的荧光染色，让模型只看明场和暗场自然光就能认出活细胞处在分裂的哪一阶段，并做成网页工作台。
-->

---

## 从 CIFAR-10 到活细胞照片：数据特点与预处理改进

<div class="grid grid-cols-[1.42fr_1fr] gap-6 items-center mt-2">
  <div class="ed-img">
    <img src="/images/fig1_dataset_eda.png" alt="3.2 万张活细胞分布与七个阶段真实显微照" class="w-full max-h-[368px] object-contain mx-auto" />
  </div>
  <div class="flex flex-col divide-y divide-[#E2E8E4] text-xs">
    <div class="pb-3.5">
      <div class="font-semibold text-[13px] text-[#18201B] mb-1">两大难题：光毒性染色 + 955:1 极度不均</div>
      <p class="!my-0 leading-relaxed">每个细胞拍 3 张 <code>66×66</code> 小图：明场看轮廓、暗场看内部颗粒、核荧光照亮 DNA。但荧光染料具光毒性，不利于长时程无损活细胞追踪；且 97.8% 都在平时长身体，最稀有的「分裂后期」全库仅 <b>15 张</b>。</p>
    </div>
    <div v-click="1" class="py-3.5">
      <div class="font-semibold text-[13px] text-[#256B4B] mb-1">数据加速：分段下载省掉 88% 流量</div>
      <p class="!my-0 leading-relaxed">官方压缩包有 1.5 GB。我们不整包下载，而是读取远端目录后<b>按字节分段只拉取 180.8 MB</b> 核心细胞图，整理成缓存文件，3.2 万张图读进内存只要 <b>0.4 秒</b>。</p>
    </div>
    <div v-click="2" class="pt-3.5">
      <div class="font-semibold text-[13px] text-[#256B4B] mb-1">防泄题切分 + 360° 旋转增强与加权抽样</div>
      <p class="!my-0 leading-relaxed">按 70/15/15 严格分出训练与测试集（15 张后期固定分 10/3/2）；把实验五的左右翻转扩成 <b>360° 任意旋转</b>（贴合细胞在液体里翻滚），并按 <code>1/√数量</code> 适度提高稀有类抽样频率。</p>
    </div>
  </div>
</div>

<!--
⏱️ 0:25–1:05（40 秒 · 2 次点击）
[进页] 先看数据和实验五 CIFAR-10 的差别：这里每个细胞拍了明场、暗场和核荧光三张小图。但荧光染料有光毒性，不利于长时程无损追踪活细胞，我们要解决的核心问题就是上线不染色、只靠前两张自然光认准细胞。同时 97.8% 都在间期长身体，分裂后期全库只有 15 张。
[点击 1] 工程上先省时间：官方包 1.5GB，我们解析目录后只分段拉取 180.8MB 核心图打成缓存，0.4 秒秒开。
[点击 2] 预处理严格防泄题切分，把左右翻转扩成 360 度旋转，再温和提高稀有分裂期的抽样频率。
-->

---
layout: two-cols-header
---

## 损失函数改进：把 7 期循环顺序写进打分规则

::left::

```python {all|1-2|4-6|8-9|all}
# 1. 算 7 个阶段在圆环上相差几格（0 到 3 格）
diff = (idx[:, None] - idx[None, :]).abs()
dist = torch.minimum(diff, 7 - diff)

# 2. 相邻阶段柔和过渡 + 按样本数量反比给稀有类加权
soft_y = F.softmax(-dist / 0.35, dim=-1)
ce = -(soft_y[y] * F.log_softmax(logits, dim=-1)).sum(-1)

# 3. 预测越偏离真实阶段，按步数平方加重扣分（仍连续可导）
pen = (F.softmax(logits, dim=-1) * dist.pow(2)[y]).sum(-1)
loss = (ce * class_weights[y]).mean() + 0.25 * pen.mean()
```

<div class="border-l-2 border-[#256B4B] pl-3 mt-3.5 text-xs flex flex-col gap-1.5 text-[#37463E]">
  <div><b>为什么改得通：</b>整段运算仍然连续可导，反向传播能把梯度直接引向稀有分裂期和正确顺序。</div>
  <div><b>配套优化：</b>把固定学习率 <code>Adam</code> 换成带权重衰减的 <code>AdamW</code>，学习率随轮数平滑下降（余弦退火）防震荡。</div>
</div>

::right::

<div class="pl-5 h-full flex flex-col justify-between gap-3">
  <div class="flex-1">
    <ClockLossDiagram />
  </div>
  <p class="!text-[11.5px] !text-[#44544C] !my-0 border-t border-[#E2E8E4] pt-2.5 leading-relaxed">
    <b>实验五的普通交叉熵哪里不行：</b>它把 7 期当成猫、狗、飞机一样互不相关。全猜最大类 G1 仅 44.4%，用普通交叉熵训出的 M1 靠常见大类拿到 77.8% 总准确率，但七期均衡分仅 48.6%，分裂期漏掉超过七成。
  </p>
</div>

<!--
⏱️ 1:05–1:45（40 秒 · 4 次代码点击）
[进页] 实验五用的标准交叉熵把 7 个阶段当成互不相关的猫和狗。全猜占比最高的 G1 只有 44.4%，普通交叉熵训出的 M1 靠常见间期拿到 77.8% 总准确率，但均衡分只有 48.6%，分裂期漏掉七成。
[点击 1 → 1–2 行] 细胞分裂像走时钟，末期结束后回到 G1。我们先算出任意两个阶段在圆环上相差几格。
[点击 2 → 4–6 行] 一边用柔和标签刻画相邻过渡，一边按样本量反比给 15 张稀有照加权（上限 12 倍防过拟合）。
[点击 3 → 8–9 行] 再按偏离格数的平方加重扣分：猜错隔壁轻罚，跨半圈乱猜重罚。
[点击 4 → 全览] 整段公式完全连续可导，配合 AdamW 和余弦学习率衰减就能直接反向传播。
-->

---

## 网络结构演进：从 3 层 CNN 到零染色蒸馏版 M6

<div class="mt-2">
  <ArchitectureDiagram />
</div>

<!--
⏱️ 1:45–2:25（40 秒 · 2 次点击）
[进页 → M1] 看网络结构怎么一步步升级。M1 复刻实验五 3 层 CNN，无归一化、全连接层占 96% 参数，极易死记大类。
[点击 1 → M2/M3、M4] M2 加残差跳线和全局平均池化，参数少了 11%、深度翻倍；M3 加轻量化注意力每秒扫约 2,890 个细胞；M4 改造 ResNet-18 首层，把 7×7 改成 3×3 并去掉首次压缩，直接在 66×66 小图上保住 4 倍染色体清晰度。
[点击 2 → M6] 但 M4 仍然依赖有光毒性的荧光染色。所以我们设计了核心模型 M6：只在训练时请 M4 当老师带教，上线后彻底去掉荧光通道，只看明场和暗场自然光。
-->

---

## 怎么做到不染色：之前的问题与跨模态带教方案

<div class="grid grid-cols-2 gap-4 mb-3 px-3.5 py-2.5 bg-[#FBF6EE] border-l-2 border-[#B86B1B] rounded-r text-[11.5px]">
  <div>
    <div class="font-semibold text-[#8A4B12] mb-0.5">问题一：染色版 M4 很准，但没解决“无损活细胞追踪”</div>
    <p class="!my-0 !text-[#4B443B] leading-snug">M4 用全 3 通道虽拿到 86.5% 均衡分，但核荧光染料存在光毒性，难以支持长时程无损活细胞培养与连续追踪。</p>
  </div>
  <div>
    <div class="font-semibold text-[#8A4B12] mb-0.5">问题二：直接删掉荧光训 M5，中期召回暴跌到 20%</div>
    <p class="!my-0 !text-[#4B443B] leading-snug">细胞核排布藏在细胞内部、明暗场对比极弱；直接去掉荧光从零硬训，外观仍是圆球的中期大量误判成 S / G2，宏平均 F1 仅 68.8%。</p>
  </div>
</div>

<div v-click="1">
  <LabelFreeMethodDiagram />
</div>

<!--
⏱️ 2:25–3:15（50 秒 · 1 次点击 · 专门把“之前的问题”和“怎么做到不染色”讲清楚）
[进页] 讲核心模型前，先直面我们前面遇到的两个卡点：第一，带荧光的 M4 虽然准，但染料有光毒性、不利于无损活细胞追踪，没解决免染色核心问题；第二，如果简单把荧光通道删掉直接训旧版 M5，因为 DNA 排布在自然光里对比极弱，圆球状的中期召回掉到 20%，错误到处乱飘。
[点击 1] 怎么破局？思路像教练带学员练盲打：利用历史库里“明暗场和核荧光一一配对”的照片，在训练期让冻结的染色教师 M4 当参照，通过三条线带教只看明场和暗场的学生 M6——一靠跨模态蒸馏把老师的特征和判断思路传过来；二挂一个虚拟荧光解码器，逼 M6 只看自然光就逐像素画出细胞核荧光，专门给分裂期加权，练出看穿细胞核的眼力；三配环形打分保住 7 期顺序。等训练完成上线后，直接撤掉老师、彻底不用染料，只拍明场和暗场并转 4 个 90 度平均推理，避开荧光光毒性，具备无损追踪潜力。
-->

---

## 虚拟荧光染色实测：只看自然光也能还原细胞核 DNA

<div class="ed-img mt-1">
  <img src="/images/fig8_virtual_staining.png" alt="M6 纯自然光虚拟荧光染色 4x7 实测对比图" class="w-full max-h-[304px] object-contain mx-auto" />
</div>

<div class="grid grid-cols-3 divide-x divide-[#DFE7E2] mt-3.5 text-xs">
  <div class="pr-4">
    <div class="font-semibold text-[#18201B] mb-0.5">只给前两行，画出了第三行</div>
    <p class="!my-0 !text-[#4B5B52] leading-snug">推理时模型只能看到最上面两行无染色自然光图；第三行是 M6 凭明暗场微弱纹理实时画出的核 DNA 虚拟荧光，最底行是真实染色对照。</p>
  </div>
  <div v-click="1" class="px-4">
    <div class="font-semibold text-[#256B4B] mb-0.5">连中期赤道板与双子核都还原出来</div>
    <p class="!my-0 !text-[#4B5B52] leading-snug">不仅间期圆核贴合精准，第 5 列中期的细长赤道板、第 6 列正在拉开的姐妹核、第 7 列分离的双子核均与真实染色高度一致。</p>
  </div>
  <div v-click="2" class="pl-4">
    <div class="font-semibold text-[#1F5A3F] mb-0.5">剔除黑背景后核前景内 r 仍达 0.980</div>
    <p class="!my-0 !text-[#4B5B52] leading-snug">4,840 细胞整图 <b>PSNR = 33.35 dB / r = 0.991</b>；仅算<b>细胞核前景内（ch4 &gt; 0.05）</b>仍达 <b>25.12 dB / r = 0.980</b>（原始明暗场基线仅 0.380），绝非黑背景凑分。</p>
  </div>
</div>

<!--
⏱️ 3:15–3:45（30 秒 · 2 次点击）
[进页] 刚才的带教方法到底有没有真让网络看懂细胞核？直接看陌生测试集上的实测对比图：模型只能看到上面两行明场和暗场，第三行是它自己画出的虚拟核荧光，最底行是用来对照的真实 PI 染色。
[点击 1] 可以看到不只是圆圆的生长期，连第 5 列最难的中期赤道板、第 6 列拉开的双叶、第 7 列两个独立子核都准确画了出来。
[点击 2] 为了防止黑色背景虚高指标，我们把黑背景剔除、只在细胞核前景区域内算相关性：整图 r 0.991，核前景内依然高达 0.980，而直接拿原始明暗场当基线只有 0.380，证实自然光特征真的学进了核 DNA 信息。
-->

---

## 七组控制变量实验对比（4,840 个陌生测试细胞）

<div class="mt-1">
  <BenchmarkTable />
</div>

<div class="grid grid-cols-3 divide-x divide-[#DFE7E2] mt-2.5 text-[11px]">
  <div v-click="1" class="pr-4">
    <div class="font-mono text-[14px] font-semibold text-[#256B4B] tabular-nums">81.4% · 0.19 格 · 97.4%</div>
    <p class="!my-0.5 !text-[#4B5B52] leading-snug">零染色 M6（4×）整体精度<b>追平 Colab 强教师 M4*</b>（81.3% / 0.19 格 / 97.3%）；同口径 1× 时 M6（81.0%）高于本地 M4（80.0%）。</p>
  </div>

  <div v-click="2" class="px-4">
    <div class="font-mono text-[14px] font-semibold text-[#186A60] tabular-nums">F1 +11.8 · 均衡 +8.0</div>
    <p class="!my-0.5 !text-[#4B5B52] leading-snug">相比旧版不染色 M5，M6 宏平均 F1 从 68.8% 升至 80.5%，均衡分提至 78.5%，分裂期召回提至 77.0%。</p>
  </div>

  <div v-click="2" class="pl-4">
    <div class="font-mono text-[14px] font-semibold text-[#6E4B16] tabular-nums">M6 vs M6a 权衡拆解</div>
    <p class="!my-0.5 !text-[#4B5B52] leading-snug">无蒸馏 M6a 保住更高分裂期召回（81.2%，中期 70%）；M6 叠加蒸馏后总准确率 +3.4%、误差降 0.036 格，中期让步至 30%。</p>
  </div>
</div>

<!--
⏱️ 3:45–4:30（45 秒 · 2 次点击）
[进页 → M1] 在 4,840 个陌生测试细胞上逐行验收，并专门标出 1× 单视角和 4× 四视角两种推理口径：实验五同款 M1 虽然总准确率 77.8%，但均衡分只有 48.6%，分裂期只抓出 27.8%。
[点击 1 → M2/M3/M4/M4*] 加残差、环形损失和预训练后，本地 M4 拿到 80.0% 总准确率和 86.5% 均衡分，Colab 上实际用来带教的强教师 M4* 拿到 81.3% 总准确率和 87.3% 均衡分。
[点击 2 → M5/M6a/M6] 看最后三行零染色演进：旧版 M5 掉到 70.5% 均衡分；换成高分辨率骨架 M6a 回到 78.7% 且分裂期召回达 81.2%；加入蒸馏与虚拟染色后，零染色 M6 在总准确率 81.4%、平均偏差 0.19 格和排序 97.4% 三项上追平甚至略超 Colab 染色教师，即便同为 1× 单视角 M6 也拿到 81.0% 高于本地 M4。同时我们也诚实呈现 M6 与 M6a 在稀有中期上的权衡。
-->

---

## 多目标权衡：零染色 M6 为何能在整体精度上追平染色教师？

<div class="grid grid-cols-[1.45fr_1fr] gap-4 mb-3.5 px-3.5 py-2 bg-[#F2F7F4] border-l-2 border-[#256B4B] rounded-r text-[11px]">
  <div>
    <span class="font-semibold text-[#184D33]">先看清哪占优：</span>
    <span class="text-[#2D3D34]">整体准确率 <b>81.4%</b> · 偏差 <b>0.19 格</b> · 排序 <b>97.4%</b> 追平 Colab 教师 M4*（81.3% / 0.19 格 / 97.3%）；同口径 1× 下 M6（81.0%）高于本地 M4（80.0%）。</span>
  </div>
  <div class="border-l border-[#D2DFD7] pl-3">
    <span class="font-semibold text-[#8A4B12]">也看清权衡点：</span>
    <span class="text-[#4B443B]">测试集仅 10 张的圆球中期上，染色教师（90–100%）与 M6a（70%）召回更高，M6 为 30%（漏判全落相邻前期）。</span>
  </div>
</div>

<div class="grid grid-cols-2 gap-x-7 gap-y-3.5 text-xs">
  <div class="border-t-2 border-[#256B4B] pt-2.5">
    <div class="flex items-baseline justify-between gap-2 mb-1">
      <span class="font-semibold text-[13px] text-[#18201B]">1. 虚拟染色提供像素级密集监督</span>
      <span class="font-mono text-[10.5px] text-[#256B4B]">核内 r=0.980 · 比 M6a +3.4%</span>
    </div>
    <p class="!my-0 !text-[#44544C] leading-snug">普通分类每张图只有 1 个标量标签，1,117 万参数易过拟合。M6 同步逐像素还原 <code>66×66</code> 核荧光（核前景内 r = 0.980），强迫网络提纯细胞核特征——特征轨迹有序度 <b>0.90</b> 高于本地染色 M4 的 <b>0.87</b>。</p>
  </div>

  <div v-click="1" class="border-t-2 border-[#186A60] pt-2.5">
    <div class="flex items-baseline justify-between gap-2 mb-1">
      <span class="font-semibold text-[13px] text-[#18201B]">2. 减少对荧光亮度波动的捷径依赖</span>
      <span class="font-mono text-[10.5px] text-[#186A60]">相对本地 M4：S 期 F1 +5.3</span>
    </div>
    <p class="!my-0 !text-[#44544C] leading-snug">核荧光存在染色深浅与曝光波动，本地 M4 在 DNA 连续复制的 <b>S 期</b>召回仅 63.6%。M6 被迫充分挖掘明场轮廓与暗场散射，将 S 期召回提至 <b>74.1%</b>，间期与前期边界更稳（接近 Colab 教师 M4* 的 77.5%）。</p>
  </div>

  <div v-click="2" class="border-t-2 border-[#4A6B82] pt-2.5">
    <div class="flex items-baseline justify-between gap-2 mb-1">
      <span class="font-semibold text-[13px] text-[#18201B]">3. 蒸馏软标签的降噪正则化效应</span>
      <span class="font-mono text-[10.5px] text-[#3B596D]">单视角 1× 已达 81.0%</span>
    </div>
    <p class="!my-0 !text-[#44544C] leading-snug">细胞周期过渡带连续渐变，非 0 即 1 的硬标签自带人工切分噪声。教师传给 M6 的柔和概率分布（如 <code>S 45% / G2 52%</code>）减少了边界死记硬背——<b>不加 4 视角旋转</b>时，M6 单次推理已达 81.0% / 0.193 格。</p>
  </div>

  <div v-click="3" class="border-t-2 border-[#B86B1B] pt-2.5">
    <div class="flex items-baseline justify-between gap-2 mb-1">
      <span class="font-semibold text-[13px] text-[#18201B]">4. 四视角 90° 对称平均压低朝向方差</span>
      <span class="font-mono text-[10.5px] text-[#8A4B12]">后期召回 50% → 100%</span>
    </div>
    <p class="!my-0 !text-[#44544C] leading-snug">流式液滴中的活细胞本就 360° 翻滚。推理时平均 <code>0°/90°/180°/270°</code> 四个视角，不增训练成本即把 M6 均衡分从 71.3% 提至 <b>78.5%</b>、准确率提至 <b>81.4%</b>（本地 M4 开 4× 亦可提至 81.0% / 97.4%）。</p>
  </div>
</div>

<div v-click="3" class="mt-4 pt-2.5 border-t border-[#E2E8E4] text-[11.5px] text-[#3B4B42]">
  <b>一句话小结：</b>并非“少看通道有魔法”，而是<b>像素级虚拟染色正则 + 软标签降噪 + 旋转对称平均</b>共同抬高了整体泛化，同时坦诚保留了罕见中期上的召回权衡。
</div>

<!--
⏱️ 4:30–5:15（45 秒 · 3 次点击 · 坦诚剖析“多目标权衡”与零染色追平教师的原因）
[进页 → 顶部 + 第 1 点] 看到上一页大家自然会问：少看一个荧光通道，为什么整体准确率和排序反而能追平带荧光的教师？我们先诚实交代权衡：在仅 10 张、外观还是圆球的中期上，染色教师和无蒸馏 M6a 召回更高；但在占绝大多数的间期、前期和整体排序上，M6 靠四个可验证的机制追平甚至略超。第一是密集监督：普通分类每张图 1 个标签，M6 同步预测 4,356 像素核荧光（核内相关性 0.980），所以比同骨架 M6a 总准确率高 3.4%，特征轨迹有序度 0.90 也高于本地 M4 的 0.87。
[点击 1 → 第 2 点] 第二是减少荧光亮度波动依赖：本地 M4 容易盯紧亮度而把 S 期压到 63.6%，M6 用足明暗场形态把 S 期拉到 74.1%，接近 Colab 强教师的 77.5%。
[点击 2 → 第 3 点] 第三是软标签降噪正则化：周期过渡带用 0/1 硬标签自带噪声，教师的柔和概率防止边界过拟合——哪怕关掉 4 视角旋转，M6 单视角 1× 也达到 81.0%。
[点击 3 → 第 4 点] 第四是物理对称性：平均 4 个 90 度视角把均衡分从 71.3% 提至 78.5%、后期稳在 100%，当然给本地 M4 同样开 4× 也能提到 81.0%，这就是完整、透明的控制变量拆解。
-->

---

## 误差落在哪：7×7 归一化混淆矩阵对比

<div class="ed-img mt-1">
  <img src="/images/fig3_confusion_matrices.png" alt="M1、M4、M5、M6 测试集 7x7 混淆矩阵对比" class="w-full max-h-[308px] object-contain mx-auto" />
</div>

<div class="grid grid-cols-3 divide-x divide-[#DFE7E2] mt-4 text-xs">
  <div class="pr-4">
    <div class="font-semibold text-[#A8242C] mb-1">M1：中期和后期一个没抓到</div>
    <p class="!my-0 !text-[#4B5B52] leading-snug">行是真实阶段，列是模型预测。最左 M1 中期、后期都是 0%，全被占多数的普通细胞吞掉了。</p>
  </div>
  <div v-click="1" class="px-4">
    <div class="font-semibold text-[#8F5408] mb-1">旧不染色 M5：中期错误到处乱飘</div>
    <p class="!my-0 !text-[#4B5B52] leading-snug">第三张 M5 把不少中期细胞误判成了 S 期和 G2 期（跨 2–3 格），末期也漏掉四分之一。</p>
  </div>
  <div v-click="2" class="pl-4">
    <div class="font-semibold text-[#256B4B] mb-1">零染色 M6：偏差严格收在隔壁 1 格</div>
    <p class="!my-0 !text-[#4B5B52] leading-snug">最右 M6 后期和末期均 100% 抓出，前期升至 78%（高于本地 M4 的 68%）；即便中期漏判 7/10，也全部落在紧邻的前期，零跨期乱猜。</p>
  </div>
</div>

<!--
⏱️ 5:15–5:50（35 秒 · 2 次点击）
[进页] 看四张 7×7 混淆矩阵，深蓝越集中在对角线越准。最左实验五 M1 漏光了中期和后期。
[点击 1] 第三张旧版不染色 M5 的中期错误散到了 S 和 G2 期，末期也掉到 75%。
[点击 2] 看最右零染色 M6：后期和末期全部 100% 抓出，前期 78% 高于本地 M4 的 68%；哪怕中期漏判的 7 张，也 100% 落在紧邻的前期，没有一个跨期乱猜，这就是平均误差降到 0.19 格的原因。
-->

---

## 逐期召回对比与 M6 纯自然光梯度热力图

<div class="ed-img mt-1">
  <img src="/images/fig5_optical_ablation_gradcam.png" alt="M4 本地染色、M5 旧不染色、M6 新不染色柱图与纯自然光 Grad-CAM" class="w-full max-h-[322px] object-contain mx-auto" />
</div>

<div class="grid grid-cols-2 gap-6 mt-3.5 text-xs border-t border-[#E2E8E4] pt-3">
  <div>
    <div class="font-semibold text-[#256B4B] mb-0.5">上方三色柱图：5/7 个阶段追平或高于本地染色 M4</div>
    <p class="!my-0 !text-[#44544C] leading-snug">绿色零染色 M6 在 <b>G1（86%）、S（74%）、前期（78%）、后期（100%）、末期（100%）</b>共 5 期追平或高于本地染色 M4；仅在 <b>G2（81% vs 89%）</b>与圆球外形<b>中期（30% vs 100%，共 10 张）</b>两期落后。</p>
  </div>
  <div v-click="1">
    <div class="font-semibold text-[#18201B] mb-0.5">下方热力图：只看自然光，AI 依然盯紧细胞核</div>
    <p class="!my-0 !text-[#44544C] leading-snug">利用反向传播梯度绘制注意力热力图（Grad-CAM）。即便彻底去掉荧光染色，M6 的红色关注区依然稳稳落在细胞核与分裂腰部，没有靠背景凑数。</p>
  </div>
</div>

<!--
⏱️ 5:50–6:25（35 秒 · 1 次点击）
[进页] 上方三色柱图把本地染色 M4、旧不染色 M5 和新零染色 M6 摆在一起：7 个阶段里，零染色 M6 在 G1、S、前期、后期、末期共 5 个阶段追平或高于本地染色对照，只在 G2（81% 对 89%）和样本仅 10 张的中期两期还有差距。
[点击 1] 下方是 M6 只看纯自然光时的梯度热力图：虽然没有核荧光高亮，但经过虚拟染色训练后，M6 的注意力红区稳稳落在细胞核和两个正在分开的子核上，证明它真看懂了明暗场里的核纹理。
-->

---

## 摘掉分类器：不染色 512 维特征里的细胞成长轨迹

<div class="ed-img mt-1">
  <img src="/images/fig6_cell_cycle_manifold.png" alt="M6 纯自然光 512 维特征降维后的连续细胞周期轨迹" class="w-full max-h-[322px] object-contain mx-auto" />
</div>

<div class="grid grid-cols-3 divide-x divide-[#DFE7E2] mt-3.5 text-xs">
  <div class="pr-4">
    <div class="font-semibold text-[#18201B] mb-0.5">完全基于零染色 512 维特征</div>
    <p class="!my-0 !text-[#4B5B52] leading-snug">摘掉 M6 最后一层 <code>Linear</code> 分类头，只输入明场+暗场照片，抽取 <b>1,457 个分层代表细胞</b>（每间期 450 个 + 全部 107 个分裂期）的 512 维特征。</p>
  </div>
  <div v-click="1" class="px-4">
    <div class="font-semibold text-[#256B4B] mb-0.5">顺序相关 0.90，高于染色对照 0.87</div>
    <p class="!my-0 !text-[#4B5B52] leading-snug">训练时从未给过坐标或时间点，但降维后间期与分裂期清晰分离、自发排成连续弯弧，第一主轴顺序相关性 <b>ρ = 0.90</b>（本地染色 M4 为 0.87）。</p>
  </div>
  <div v-click="2" class="pl-4">
    <div class="font-semibold text-[#256B4B] mb-0.5">以 G1 为起点测算环状发育进度</div>
    <p class="!my-0 !text-[#4B5B52] leading-snug">以 G1 质心为起点沿扩散流形测距（DPT，整体相关 <b>ρ = 0.69</b>，高于 M4 的 0.60）：间期依次递增，末期沿圆环折返靠近 G1，契合周期循环结构。</p>
  </div>
</div>

<!--
⏱️ 6:25–7:00（35 秒 · 2 次点击）
[进页] 为了验证零染色 M6 没在死记标签，我们把最后一层分类器摘掉，只输入纯自然光图，从测试集分层抽取 1,457 个代表细胞（含全部 107 个分裂期），取出倒数第二层的 512 维特征。
[点击 1] 投到二维平面上，间期和分裂期清晰分离并自发排成一条连续彩虹弯弧，第一主轴顺序相关性高达 0.90，高于同采样下本地染色 M4 的 0.87。
[点击 2] 以 G1 质心为起点沿流形测算扩散距离，整体相关度达到 0.69；而且可以看到右图末期数值回折向 G1，正好体现了细胞分裂结束后重回下一轮 G1 的环状几何。
-->

---

## 测试时不关 Dropout：让不染色模型学会说“我拿不准”

<div class="ed-img mt-1">
  <img src="/images/fig7_uncertainty_ood.png" alt="M6 零染色全测试集 4840 细胞不确定度分布与人机协同曲线" class="w-full max-h-[252px] object-contain mx-auto" />
</div>

<div class="grid grid-cols-[1.18fr_1fr] gap-5 items-center mt-2.5">
  <div>

```python
# src/models.py — 锁死归一化层，测试时故意保持 Dropout 开启连测 12 次
self.eval()
for m in self.modules():
    if isinstance(m, (nn.Dropout, nn.Dropout2d)): m.train()
probs = torch.stack([F.softmax(self(x), -1) for _ in range(12)]).mean(0)
entropy = -(probs * probs.clamp(min=1e-8).log()).sum(-1)  # 分歧越大值越高
```

  </div>
  <div class="flex flex-col gap-2 text-xs">
    <div v-click="1" class="border-l-2 border-[#C82834] pl-3">
      <div class="font-semibold text-[#18201B]">判对稳、判错晃，并可拦截典型气泡伪影</div>
      <p class="!my-0.5 !text-[#4B5B52] leading-snug">在完整 <b>4,840 个测试细胞</b>上，判对分歧均值 <b>0.46</b>，判错升至 <b>0.65</b>；整体随机扰动 OOD 区分有限（AUROC = 0.58），但失焦气泡假图（熵 1.53–1.67）可被可靠拦截。</p>
    </div>
    <div v-click="2" class="border-l-2 border-[#256B4B] pl-3">
      <div class="font-semibold text-[#18201B]">人机配合：全测试集自动准确率 81.1% → 85.4%</div>
      <p class="!my-0.5 !text-[#4B5B52] leading-snug">无需重训新模型：仅把最拿不准的 <b>15%</b> 疑难细胞（含不染色难辨边界）交人工复核，其余 <b>85%</b> 零染色自动判读准确率由 <b>81.1%</b> 升至 <b>85.4%</b>。</p>
    </div>
  </div>
</div>

<!--
⏱️ 7:00–7:40（40 秒 · 2 次点击）
[进页] 实验五学过测试调用 eval() 会关闭 Dropout。我们加了左下 6 行代码：锁死归一化层、故意保持 Dropout 开启把同一张自然光细胞连测 12 次，看 12 次答案分歧有多大。
[点击 1] 在全部 4,840 个测试细胞上，判对样本分歧均值只有 0.46，判错样本跳到 0.65。我们也诚实测试了随机加噪等合成 OOD：单靠 Dropout 熵整体 OOD AUROC 为 0.58 区分度有限，但面对显微镜常见的严重失焦或气泡假图（熵 1.53 到 1.67）可以可靠触发预警。
[点击 2] 看右图全测试集曲线：只把最拿不准的 15% 交给人工复核，剩下 85% 全自动不染色判读准确率从 81.1% 升到 85.4%。
-->

---

## 四个零染色单细胞与气泡假图的实测结果

<div class="ed-img mt-1">
  <img src="/images/case_examples_4panel.png" alt="M6 零染色四个真实测试细胞与气泡假图实测结果" class="w-full max-h-[345px] object-contain mx-auto" />
</div>

<div class="mt-3 pt-2 border-t border-[#E2E8E4] flex items-center justify-between gap-4 text-xs text-[#3C4B43]">
  <span><b>全流程零荧光染色：</b>G1（96.1%） · 中期（93.4%，重建赤道板） · 极稀有末期（92.1%，重建双子核） · 失焦气泡假图（不确定度 1.67 拦截）</span>
  <span class="font-mono text-[11px] text-[#256B4B] shrink-0">outputs/demo_examples/</span>
</div>

<!--
⏱️ 7:40–8:05（25 秒）
看四个 100% 不染色的单细胞实测例子：前三列只输入明场和暗场，第四列是 M6 实时画出来的 AI 虚拟荧光染色。第一行 G1 96.1% 稳过；第二行中期 93.4% 认出并画出了清晰赤道板；第三行全库仅 27 张的末期 92.1% 认出并还原出两个分开的子核；第四行失焦气泡假图不确定度 1.67，自动拦下。
-->

---

## 工作台实测：零染色实时虚拟荧光与暗室假图拦截

<div class="grid grid-cols-2 gap-5 mt-2">
  <div class="flex flex-col gap-2">
    <div class="ed-img">
      <img src="/images/vue_inspect_light.png" alt="日间模式 M6 零染色识别中期细胞并实时生成 AI 虚拟荧光截图" class="w-full max-h-[296px] object-contain mx-auto" />
    </div>
    <div class="border-l-2 border-[#256B4B] pl-2.5 text-xs">
      <div class="flex items-center justify-between gap-2">
        <span class="font-semibold text-[#18201B]">例 1：零染色识别中期 + 实时 AI 虚拟荧光</span>
        <span class="font-mono text-[10.5px] text-[#5B6C63]">默认 M6 2ch 零染色</span>
      </div>
      <p class="!my-0.5 !text-[#4B5B52] text-[11.5px] leading-snug">只输入明场+暗场：105 毫秒认出中期（93.5%）、低分歧放行，并在载物台实时生成 AI 虚拟核荧光，也可一键切回 M4 染色对照。</p>
    </div>
  </div>

  <div v-click="1" class="flex flex-col gap-2">
    <div class="ed-img">
      <img src="/images/vue_inspect_ood_dark.png" alt="荧光暗室模式拖入气泡假图触发预警截图" class="w-full max-h-[296px] object-contain mx-auto" />
    </div>
    <div class="border-l-2 border-[#C82834] pl-2.5 text-xs">
      <div class="flex items-center justify-between gap-2">
        <span class="font-semibold text-[#18201B]">例 2：暗室模式拦截气泡假图</span>
        <span class="font-mono text-[10.5px] text-[#5B6C63]">example_OOD_bubble_artifact.png</span>
      </div>
      <p class="!my-0.5 !text-[#4B5B52] text-[11.5px] leading-snug">一键切至护眼暗室配色，点选或拖入失焦气泡假图后把握度跌至 38.1%、不确定度升至 1.53，周期环转红提醒人工复核。</p>
    </div>
  </div>
</div>

<!--
⏱️ 8:05–8:30（25 秒 · 1 次点击）
[进页 → 例 1] 我们把零染色 M6 和虚拟荧光解码器做成网页工作台。左图打开默认就是 2 通道零染色 M6：输入中期自然光细胞，105 毫秒认出中期并画出亮金色的 AI 虚拟荧光赤道板，想对比时还能一键切到染色参照 M4。
[点击 1 → 例 2] 右图切到显微镜暗室模式，拖入失焦气泡假图后不确定度升到 1.53、把握度只有 38%，周期环立刻变红拦截。
-->

---

## 工作台实测：300 细胞零染色批量体检与暂停续训

<div class="grid grid-cols-2 gap-5 mt-2">
  <div class="flex flex-col gap-2">
    <div class="ed-img">
      <img src="/images/vue_cytometer_light.png" alt="M6 零染色批量统计 300 个测试细胞并导出 CSV 截图" class="w-full max-h-[282px] object-contain mx-auto" />
    </div>
    <div class="border-l-2 border-[#256B4B] pl-2.5 text-xs">
      <div class="flex items-center justify-between gap-2">
        <span class="font-semibold text-[#18201B]">例 3：300 细胞零染色一键出体检表</span>
        <span class="font-mono text-[10.5px] text-[#5B6C63]">M6 2ch · 导出 CSV</span>
      </div>
      <p class="!my-0.5 !text-[#4B5B52] text-[11.5px] leading-snug">用零染色 M6 测完 300 个细胞（与单细胞同口径 4 视角平均），自动算出生长活跃占比与分裂占比，生成分布柱图和可导出明细表。</p>
    </div>
  </div>

  <div v-click="1" class="flex flex-col gap-2">
    <div class="ed-img">
      <img src="/images/vue_train_light.png" alt="网页端在线调参、暂停存盘与续训截图" class="w-full max-h-[282px] object-contain mx-auto" />
    </div>
    <div class="border-l-2 border-[#256B4B] pl-2.5 text-xs">
      <div class="flex items-center justify-between gap-2">
        <span class="font-semibold text-[#18201B]">例 4：网页在线调参、暂停与续训</span>
        <span class="font-mono text-[10.5px] text-[#5B6C63]">自动保存 4 类断点</span>
      </div>
      <p class="!my-0.5 !text-[#4B5B52] text-[11.5px] leading-snug">选好结构与学习率跑 2 轮后点击暂停：实时绘制双曲线，后台自动保存最优、最新与暂停权重，随时接着训。</p>
    </div>
  </div>
</div>

<div v-click="1" class="mt-3 pt-2 border-t border-[#E2E8E4] flex items-center justify-between text-[11.5px] text-[#4B5B52]">
  <span>工程实现：实验五式单脚本 → Colab GPU 云端训练蒸馏 → 前后端分离显微工作台（FastAPI + Vue 3）</span>
  <span class="font-mono text-[#256B4B] shrink-0">uv run python server.py</span>
</div>

<!--
⏱️ 8:30–8:50（20 秒 · 1 次点击）
[进页 → 例 3] 左图是面向生物实验员的零染色批量统计：用同口径 4 视角零染色 M6 测完 300 个细胞，自动出增殖指数、分裂指数和可下载表格。
[点击 1 → 例 4] 右图是在线控训台：支持在线改结构与学习率、跑两轮后暂停存盘再续训，也支持把 GitHub Release 发布的蒸馏权重直接拉到本地调用。
-->

---

## 总结、局限与后续计划

<div class="grid grid-cols-2 gap-8 mt-4 text-xs">
  <div class="border-t-2 border-[#256B4B] pt-3.5 flex flex-col gap-2.5">
    <div class="text-sm font-semibold text-[#18201B]">我们落地的五项改进</div>
    <p class="!my-0 leading-relaxed"><b>1. 数据与采样</b>：分段拉取省 88% 流量（0.4 秒全库秒开），防泄题切分、360° 旋转增强与温和加权抽样。</p>
    <p class="!my-0 leading-relaxed"><b>2. 损失与骨架</b>：把 7 期循环顺序写进打分规则，去大连接层、改小 ResNet-18 首层保住 4 倍小图细节。</p>
    <p class="!my-0 leading-relaxed"><b>3. 真正免染色（M6）</b>：训练期借染色教师蒸馏 + 虚拟荧光（整图 r=0.991、核内 0.980），上线零染色准确率 <b>81.4%</b>、偏差 <b>0.19 格</b>、排序 <b>97.4%</b> 追平染色教师。</p>
    <p class="!my-0 leading-relaxed"><b>4. 可解释与质控</b>：零染色热力图聚焦细胞核、512 维特征还原 0.90 连续轨迹，全测试集开 Dropout 将自动准确率由 81.1% 推至 <b>85.4%</b>。</p>
    <p class="!my-0 leading-relaxed"><b>5. 网页工作台</b>：默认零染色推理 + 实时 AI 虚拟荧光、暗室模式、批量出表与暂停续训。</p>
  </div>

  <div v-click="1" class="border-t-2 border-[#C5A467] pt-3.5 flex flex-col gap-2.5">
    <div class="text-sm font-semibold text-[#18201B]">局限与下一步</div>
    <p class="!my-0 leading-relaxed"><b>极稀有类样本少与权衡</b>：测试集后期仅 2 张、末期 4 张、中期 10 张（M6a 中期召回 70%，M6 整体更优但中期 30% 且全落相邻前期）；下一步做 5 折交叉抽考与多模型融合。</p>
    <p class="!my-0 leading-relaxed"><b>OOD 检出与中期微弱对比</b>：MC-Dropout 对随机轻度扰动区分有限（AUROC = 0.58），计划引入特征空间马氏距离 / 能量分，并用无标注明场自监督预训练拉升中期对比。</p>
    <p class="!my-0 leading-relaxed"><b>跨仪器泛化</b>：目前数据来自同一台成像流式细胞仪，后续补充不同亮度、对比度与死细胞过滤，提高跨实验室可用性。</p>
  </div>
</div>

<div v-click="2" class="mt-5 pt-3 border-t border-[#E2E8E4] flex items-center justify-between gap-4 text-xs text-[#4B5B52]">
  <div class="flex flex-col gap-0.5">
    <span>谢谢聆听，欢迎现场拖拽 <code>outputs/demo_examples/</code> 试测零染色与虚拟荧光 · 李冠烨 · 许辰楠 · 邢艺瀚</span>
    <a href="https://github.com/pi-dal/Introduction-to-Artificial-Intelligence-pre" target="_blank" class="font-mono text-[11px] text-[#256B4B] hover:underline !border-none">
      https://github.com/pi-dal/Introduction-to-Artificial-Intelligence-pre
    </a>
  </div>
  <span class="font-mono text-[#256B4B] shrink-0">uv run python server.py</span>
</div>

<!--
⏱️ 8:50–9:15（25 秒 · 2 次点击，留约 45 秒现场实机演示）
[进页] 总结五项改进：数据采样、环形打分与小图骨架、跨模态蒸馏与虚拟染色实现“上线零染色”并追平染色教师整体精度，外加可解释轨迹、不确定性质控和网页工作台落地。
[点击 1] 也诚实汇报三点局限：稀有阶段样本极少带来波动且 M6 与 M6a 在中期上存在权衡，下一步会补 5 折交叉验证与融合；MC-Dropout 对轻度噪声 OOD 区分度有限，会补充特征空间 OOD 打分与自监督预训练；后续也会扩充跨仪器适配。
[点击 2] 谢谢大家，最后 45 秒欢迎现场挑细胞或假图直接拖进网页工作台试测。
-->
