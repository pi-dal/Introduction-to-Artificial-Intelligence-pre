<script setup lang="ts">
import { computed } from 'vue'
import type { PhaseInfo } from '../types'

const props = defineProps<{
  phases: PhaseInfo[]
  activePhase: string
  predictedPhase?: string | null
  warnFlag?: boolean
}>()

const emit = defineEmits<{
  select: [phaseName: string]
}>()

const SHORT_LABELS: Record<string, string> = {
  G1: 'G1',
  S: 'S',
  G2: 'G2',
  Prophase: 'Pro',
  Metaphase: 'Meta',
  Anaphase: 'Ana',
  Telophase: 'Telo',
}

const CX = 120
const CY = 120
const R = 84

const nodes = computed(() => {
  const list = props.phases
  const n = Math.max(list.length, 1)
  return list.map((ph, idx) => {
    // 从正上方 (-90°) 顺时针排布 7 个细胞周期节点
    const angle = (-90 + (360 / n) * idx) * (Math.PI / 180)
    const x = CX + R * Math.cos(angle)
    const y = CY + R * Math.sin(angle)
    const lx = CX + (R + 24) * Math.cos(angle)
    const ly = CY + (R + 24) * Math.sin(angle)
    return {
      ...ph,
      short: SHORT_LABELS[ph.name] ?? ph.name,
      x,
      y,
      lx,
      ly,
      isSelected: props.activePhase === ph.name,
      isPredicted: props.predictedPhase === ph.name,
    }
  })
})

const centerLabel = computed(() => {
  if (props.warnFlag)
    return { title: 'OOD 复核', sub: '高熵预警' }
  if (props.predictedPhase) {
    const found = props.phases.find(p => p.name === props.predictedPhase)
    return {
      title: SHORT_LABELS[props.predictedPhase] ?? props.predictedPhase,
      sub: found?.group === 'mitotic' ? '有丝分裂期' : '细胞间期',
    }
  }
  return { title: '7 期闭环', sub: '点击节点取样' }
})
</script>

<template>
  <div class="flex flex-col items-center">
    <svg
      viewBox="0 0 240 240"
      class="h-44 w-44 select-none"
      role="img"
      aria-label="七期有丝分裂细胞周期交互环"
    >
      <defs>
        <radialGradient id="bioCellHalo" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="currentColor" stop-opacity="0.14" />
          <stop offset="100%" stop-color="currentColor" stop-opacity="0" />
        </radialGradient>
      </defs>

      <!-- 有机胞质呼吸光晕 -->
      <circle
        :cx="CX"
        :cy="CY"
        r="52"
        class="color-active bio-ring-pulse"
        fill="url(#bioCellHalo)"
      />

      <!-- 闭环主轨道 -->
      <circle
        :cx="CX"
        :cy="CY"
        :r="R"
        fill="none"
        stroke="currentColor"
        stroke-opacity="0.16"
        stroke-width="2"
      />

      <!-- 缓慢循环的生命脉冲弧 -->
      <g class="bio-orbit-track">
        <circle
          :cx="CX"
          :cy="CY"
          :r="R"
          fill="none"
          stroke="currentColor"
          class="color-active"
          stroke-opacity="0.55"
          stroke-width="2.5"
          stroke-dasharray="28 500"
          stroke-linecap="round"
        />
      </g>

      <!-- 间期 / 分裂期内圈细刻度 -->
      <circle
        :cx="CX"
        :cy="CY"
        r="58"
        fill="none"
        stroke="currentColor"
        stroke-opacity="0.1"
        stroke-width="1"
        stroke-dasharray="3 5"
      />

      <!-- 中心读数 -->
      <text
        :x="CX"
        :y="CY - 3"
        text-anchor="middle"
        class="text-lg font-medium fill-current"
        :class="warnFlag ? 'color-scale-critical' : 'color-base'"
      >
        {{ centerLabel.title }}
      </text>
      <text
        :x="CX"
        :y="CY + 16"
        text-anchor="middle"
        class="text-[10.5px] fill-current color-muted"
      >
        {{ centerLabel.sub }}
      </text>

      <!-- 7 个周期交互节点 -->
      <g
        v-for="node in nodes"
        :key="node.name"
        role="button"
        tabindex="0"
        :aria-label="`选择 ${node.cn} (${node.name}) 测试样本`"
        class="cursor-pointer group outline-none focus-visible:opacity-90"
        @click="emit('select', node.name)"
        @keydown.enter.prevent="emit('select', node.name)"
        @keydown.space.prevent="emit('select', node.name)"
      >
        <circle
          v-if="node.isPredicted || node.isSelected"
          :cx="node.x"
          :cy="node.y"
          r="15"
          :fill="node.color"
          fill-opacity="0.18"
        />
        <circle
          :cx="node.x"
          :cy="node.y"
          :r="node.isPredicted ? 10 : node.isSelected ? 9 : 6.5"
          :fill="node.color"
          stroke="var(--un-preset-theme-colors-bg-base, #fff)"
          stroke-width="2"
          class="transition-all duration-200"
        />
        <text
          :x="node.lx"
          :y="node.ly + 3.5"
          text-anchor="middle"
          class="text-[10.5px] font-mono transition-colors fill-current"
          :class="node.isSelected || node.isPredicted ? 'color-base font-medium' : 'color-muted'"
        >
          {{ node.short }}
        </text>
      </g>
    </svg>
  </div>
</template>
