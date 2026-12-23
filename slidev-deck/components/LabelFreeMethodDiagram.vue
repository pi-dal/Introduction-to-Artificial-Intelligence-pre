<template>
  <svg viewBox="0 0 880 270" class="w-full h-auto block select-none">
    <defs>
      <marker id="lf-arrow-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#6F8278" />
      </marker>
      <marker id="lf-arrow-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#256B4B" />
      </marker>
      <marker id="lf-arrow-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#4A6B82" />
      </marker>
    </defs>

    <!-- ZONE A: TRAINING PHASE -->
    <rect x="1" y="1" width="568" height="268" rx="6" fill="#FFFFFF" stroke="#D8E2DC" stroke-width="1.2" />
    <text x="16" y="23" fill="#23332B" style="font-size: 12px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      训练期 · 利用历史配对照片带教（只需训练一次）
    </text>
    <line x1="16" y1="31" x2="554" y2="31" stroke="#EAEFEA" stroke-width="1" />

    <!-- Teacher Input (3ch) -->
    <rect x="16" y="45" width="124" height="50" rx="4" fill="#F1F5F8" stroke="#B7C8D5" stroke-width="1" />
    <text x="78" y="66" text-anchor="middle" fill="#274356" style="font-size: 11px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      明场 + 暗场 + 核荧光
    </text>
    <text x="78" y="83" text-anchor="middle" fill="#5A7282" style="font-size: 9.8px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      3 通道配对原图
    </text>

    <!-- Arrow Input -> Teacher -->
    <line x1="140" y1="70" x2="164" y2="70" stroke="#4A6B82" stroke-width="1.5" marker-end="url(#lf-arrow-blue)" />

    <!-- Teacher Model M4 -->
    <rect x="166" y="43" width="150" height="54" rx="4" fill="#E9F1F6" stroke="#4A6B82" stroke-width="1.2" />
    <text x="241" y="65" text-anchor="middle" fill="#1F3A4C" style="font-size: 11.2px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      染色教师 M4（冻结）
    </text>
    <text x="241" y="83" text-anchor="middle" fill="#496578" style="font-size: 9.8px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      已知 DNA 形态，仅作参照
    </text>

    <!-- Student Input (2ch) -->
    <rect x="16" y="152" width="124" height="54" rx="4" fill="#EDF6F1" stroke="#7EB098" stroke-width="1.2" />
    <text x="78" y="174" text-anchor="middle" fill="#184C33" style="font-size: 11px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      只给明场 + 暗场
    </text>
    <text x="78" y="192" text-anchor="middle" fill="#3D6B54" style="font-size: 9.8px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      2 通道，绝不看荧光
    </text>

    <!-- Arrow Input -> Student -->
    <line x1="140" y1="179" x2="164" y2="179" stroke="#256B4B" stroke-width="1.6" marker-end="url(#lf-arrow-green)" />

    <!-- Student Model M6 -->
    <rect x="166" y="150" width="150" height="58" rx="4" fill="#E6F3EC" stroke="#256B4B" stroke-width="1.4" />
    <text x="241" y="173" text-anchor="middle" fill="#13422B" style="font-size: 11.5px; font-weight: 700; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      纯自然光学生 M6
    </text>
    <text x="241" y="191" text-anchor="middle" fill="#2E5D46" style="font-size: 9.8px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      小图改造版 ResNet-18
    </text>

    <!-- Warm-start dashed link M4 -> M6 -->
    <line x1="241" y1="97" x2="241" y2="148" stroke="#6F8278" stroke-width="1.2" stroke-dasharray="3 3" marker-end="url(#lf-arrow-gray)" />
    <rect x="179" y="112" width="124" height="20" rx="10" fill="#FAFBF9" stroke="#D5DFD9" stroke-width="0.9" />
    <text x="241" y="125.5" text-anchor="middle" fill="#495C52" style="font-size: 9.5px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      借 M4 前两通道热启动
    </text>

    <!-- Three Supervision Branches on Right of Zone A -->
    <!-- Branch 1: Cross-modal KD -->
    <path d="M 316 65 L 348 65" fill="none" stroke="#4A6B82" stroke-width="1.4" marker-end="url(#lf-arrow-blue)" />
    <path d="M 316 164 C 334 164, 330 82, 348 82" fill="none" stroke="#256B4B" stroke-width="1.4" marker-end="url(#lf-arrow-green)" />
    <rect x="350" y="43" width="204" height="54" rx="4" fill="#F4F8FA" stroke="#B7C8D5" stroke-width="1" />
    <text x="362" y="63" fill="#1F3A4C" style="font-size: 11px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      1. 跨模态蒸馏（老师传思路）
    </text>
    <text x="362" y="81" fill="#4B606E" style="font-size: 9.8px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      对齐 M4 的 512 维特征与 7 类概率
    </text>

    <!-- Branch 2: Virtual Staining Decoder -->
    <path d="M 316 179 C 334 179, 332 139, 348 139" fill="none" stroke="#256B4B" stroke-width="1.6" marker-end="url(#lf-arrow-green)" />
    <rect x="350" y="110" width="204" height="58" rx="4" fill="#EDF6F1" stroke="#256B4B" stroke-width="1.2" />
    <text x="362" y="131" fill="#15472E" style="font-size: 11px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      2. 虚拟荧光解码器（逼出核细节）
    </text>
    <text x="362" y="148" fill="#325D48" style="font-size: 9.8px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      仅靠明暗场逐像素画出 PI 核荧光
    </text>
    <text x="362" y="161" fill="#4F7361" style="font-size: 9px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      分裂期像素重点加权 · 练出辨核眼力
    </text>

    <!-- Branch 3: Cyclic Ordinal Loss -->
    <path d="M 316 194 C 334 194, 332 208, 348 208" fill="none" stroke="#6F8278" stroke-width="1.4" marker-end="url(#lf-arrow-gray)" />
    <rect x="350" y="181" width="204" height="52" rx="4" fill="#F8FAF8" stroke="#CFDAD3" stroke-width="1" />
    <text x="362" y="201" fill="#23332B" style="font-size: 11px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      3. 7 期环形打分（类别加权）
    </text>
    <text x="362" y="219" fill="#52645B" style="font-size: 9.8px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      保住 7 期顺序，防止稀有分裂期被淹没
    </text>

    <!-- Bottom note inside Zone A -->
    <text x="16" y="255" fill="#5B6E64" style="font-size: 9.8px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      两阶段训练（Colab T4）：先联合学出强表征，再对蒸馏项做类别加权精调，不丢稀有分裂期
    </text>

    <!-- TRANSITION ARROW -->
    <line x1="574" y1="135" x2="604" y2="135" stroke="#256B4B" stroke-width="2.4" marker-end="url(#lf-arrow-green)" />
    <text x="589" y="122" text-anchor="middle" fill="#1F5A3F" style="font-size: 9.8px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      上线
    </text>

    <!-- ZONE B: DEPLOYMENT PHASE -->
    <rect x="610" y="1" width="269" height="268" rx="6" fill="#EEF5F0" stroke="#256B4B" stroke-width="1.4" />
    <text x="626" y="23" fill="#15472E" style="font-size: 12px; font-weight: 700; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      上线推理期 · 100% 零染色
    </text>

    <!-- Discarded notice -->
    <rect x="626" y="34" width="237" height="24" rx="4" fill="#FBF2E8" stroke="#E0C3A0" stroke-width="1" />
    <text x="744.5" y="49.5" text-anchor="middle" fill="#8A4B12" style="font-size: 10px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      × 撤掉染色教师 M4   × 不用任何荧光染料
    </text>

    <!-- Live Input -->
    <rect x="626" y="69" width="237" height="44" rx="4" fill="#FFFFFF" stroke="#B6CFC0" stroke-width="1" />
    <text x="744.5" y="88" text-anchor="middle" fill="#18201B" style="font-size: 11px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      实拍输入：仅明场 + 暗场（2 通道）
    </text>
    <text x="744.5" y="104" text-anchor="middle" fill="#4E6257" style="font-size: 9.6px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      免荧光光毒性，具备无损活细胞追踪潜力
    </text>

    <line x1="744.5" y1="113" x2="744.5" y2="127" stroke="#256B4B" stroke-width="1.6" marker-end="url(#lf-arrow-green)" />

    <!-- M6 Inference + 4-rot TTA -->
    <rect x="626" y="129" width="237" height="48" rx="4" fill="#256B4B" />
    <text x="744.5" y="149" text-anchor="middle" fill="#FFFFFF" style="font-size: 11.2px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      M6 独立推理 + 4 视角 90° 旋转平均
    </text>
    <text x="744.5" y="166" text-anchor="middle" fill="#D4EBDD" style="font-size: 9.6px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      贴合液滴中细胞翻滚对称性，消除朝向波动
    </text>

    <!-- Split arrows to outputs -->
    <path d="M 710 177 L 684 193" fill="none" stroke="#256B4B" stroke-width="1.5" marker-end="url(#lf-arrow-green)" />
    <path d="M 779 177 L 805 193" fill="none" stroke="#256B4B" stroke-width="1.5" marker-end="url(#lf-arrow-green)" />

    <!-- Output 1: Classification -->
    <rect x="626" y="195" width="114" height="62" rx="4" fill="#FFFFFF" stroke="#256B4B" stroke-width="1.2" />
    <text x="683" y="214" text-anchor="middle" fill="#15472E" style="font-size: 10.8px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      7 期周期判别
    </text>
    <text x="683" y="232" text-anchor="middle" fill="#18201B" style="font-size: 10px; font-weight: 600; font-family: 'JetBrains Mono', monospace;">
      81.4% · 0.19 格
    </text>
    <text x="683" y="247" text-anchor="middle" fill="#52655B" style="font-size: 9.3px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      整体精度追平染色教师
    </text>

    <!-- Output 2: Virtual Stain -->
    <rect x="749" y="195" width="114" height="62" rx="4" fill="#FFFFFF" stroke="#C59C55" stroke-width="1.2" />
    <text x="806" y="214" text-anchor="middle" fill="#7D4E0D" style="font-size: 10.8px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      附赠虚拟荧光
    </text>
    <text x="806" y="232" text-anchor="middle" fill="#18201B" style="font-size: 9.3px; font-weight: 600; font-family: 'JetBrains Mono', monospace;">
      r=0.991(核0.980)
    </text>
    <text x="806" y="247" text-anchor="middle" fill="#52655B" style="font-size: 9.3px; font-family: 'DM Sans', 'PingFang SC', sans-serif;">
      网页端实时生成复核
    </text>
  </svg>
</template>
