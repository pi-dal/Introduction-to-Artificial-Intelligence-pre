<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{
  history: {
    train_loss: number[]
    val_loss: number[]
    val_acc: number[]
    val_bal_acc: number[]
    val_macro_f1: number[]
  }
}>()

const W = 380
const H = 176
const PAD = { t: 16, r: 14, b: 26, l: 38 }
const PW = W - PAD.l - PAD.r
const PH = H - PAD.t - PAD.b

const hasData = computed(() => (props.history.train_loss?.length ?? 0) > 0)

function toPoints(values: number[], yMin: number, yMax: number) {
  const n = values.length
  if (!n)
    return ''
  const span = Math.max(yMax - yMin, 1e-4)
  return values.map((v, i) => {
    const x = n === 1 ? PAD.l + PW / 2 : PAD.l + (i / (n - 1)) * PW
    const y = PAD.t + (1 - (v - yMin) / span) * PH
    return `${x.toFixed(1)},${y.toFixed(1)}`
  }).join(' ')
}

function lastCoords(values: number[], yMin: number, yMax: number) {
  const n = values.length
  if (!n)
    return null
  const span = Math.max(yMax - yMin, 1e-4)
  const v = values[n - 1]
  const x = n === 1 ? PAD.l + PW / 2 : PAD.l + PW
  const y = PAD.t + (1 - (v - yMin) / span) * PH
  return { x, y, v }
}

const lossRange = computed(() => {
  const all = [...(props.history.train_loss || []), ...(props.history.val_loss || [])]
  if (!all.length)
    return { min: 0, max: 1 }
  const mn = Math.min(...all)
  const mx = Math.max(...all)
  const pad = Math.max((mx - mn) * 0.16, 0.08)
  return { min: Math.max(0, mn - pad), max: mx + pad }
})

const trainLossPts = computed(() => toPoints(props.history.train_loss || [], lossRange.value.min, lossRange.value.max))
const valLossPts = computed(() => toPoints(props.history.val_loss || [], lossRange.value.min, lossRange.value.max))
const balAccPts = computed(() => toPoints(props.history.val_bal_acc || [], 0, 1))
const f1Pts = computed(() => toPoints(props.history.val_macro_f1 || [], 0, 1))
const accPts = computed(() => toPoints(props.history.val_acc || [], 0, 1))

const trainLast = computed(() => lastCoords(props.history.train_loss || [], lossRange.value.min, lossRange.value.max))
const valLast = computed(() => lastCoords(props.history.val_loss || [], lossRange.value.min, lossRange.value.max))
const balLast = computed(() => lastCoords(props.history.val_bal_acc || [], 0, 1))
const f1Last = computed(() => lastCoords(props.history.val_macro_f1 || [], 0, 1))
</script>

<template>
  <div class="grid gap-3 md:grid-cols-2">
    <!-- Loss Chart -->
    <div class="p-3 bio-well">
      <div class="mb-2 flex items-center justify-between">
        <span class="text-xs font-medium color-base">训练与验证损失</span>
        <div class="text-micro color-muted flex gap-3 items-center">
          <span class="flex gap-1 items-center"><i class="rounded-full bg-[#2F8A61] inline-block h-2 w-2" />Train</span>
          <span class="flex gap-1 items-center"><i class="rounded-full bg-[#D97706] inline-block h-2 w-2" />Val</span>
        </div>
      </div>

      <div v-if="!hasData" class="text-xs color-faint flex h-40 items-center justify-center">
        启动训练后实时绘制损失收敛轨迹
      </div>

      <svg v-else :viewBox="`0 0 ${W} ${H}`" class="h-auto w-full">
        <g v-for="t in 4" :key="t">
          <line
            :x1="PAD.l"
            :x2="W - PAD.r"
            :y1="PAD.t + ((t - 1) / 3) * PH"
            :y2="PAD.t + ((t - 1) / 3) * PH"
            stroke="currentColor"
            stroke-opacity="0.1"
            stroke-dasharray="3 3"
          />
          <text
            :x="PAD.l - 6"
            :y="PAD.t + ((t - 1) / 3) * PH + 3"
            text-anchor="end"
            class="text-[9.5px] font-mono fill-current color-faint"
          >
            {{ (lossRange.max - ((t - 1) / 3) * (lossRange.max - lossRange.min)).toFixed(2) }}
          </text>
        </g>

        <polyline :points="trainLossPts" fill="none" stroke="#2F8A61" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
        <polyline :points="valLossPts" fill="none" stroke="#D97706" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
        <circle v-if="trainLast" :cx="trainLast.x" :cy="trainLast.y" r="3.5" fill="#2F8A61" />
        <circle v-if="valLast" :cx="valLast.x" :cy="valLast.y" r="3.5" fill="#D97706" />

        <text :x="PAD.l" :y="H - 6" class="text-[9.5px] font-mono fill-current color-faint">Epoch 1</text>
        <text :x="W - PAD.r" :y="H - 6" text-anchor="end" class="text-[9.5px] font-mono fill-current color-faint">
          Epoch {{ history.train_loss.length }}
        </text>
      </svg>
    </div>

    <!-- Metric Chart -->
    <div class="p-3 bio-well">
      <div class="mb-2 flex items-center justify-between">
        <span class="text-xs font-medium color-base">验证集平衡准确率与 Macro-F1</span>
        <div class="text-micro color-muted flex gap-3 items-center">
          <span class="flex gap-1 items-center"><i class="rounded-full bg-[#2F8A61] inline-block h-2 w-2" />BalAcc</span>
          <span class="flex gap-1 items-center"><i class="rounded-full bg-[#6D4AFF] inline-block h-2 w-2" />Macro-F1</span>
        </div>
      </div>

      <div v-if="!hasData" class="text-xs color-faint flex h-40 items-center justify-center">
        等待首个验证轮次完成
      </div>

      <svg v-else :viewBox="`0 0 ${W} ${H}`" class="h-auto w-full">
        <g v-for="t in 5" :key="t">
          <line
            :x1="PAD.l"
            :x2="W - PAD.r"
            :y1="PAD.t + ((t - 1) / 4) * PH"
            :y2="PAD.t + ((t - 1) / 4) * PH"
            stroke="currentColor"
            stroke-opacity="0.1"
            stroke-dasharray="3 3"
          />
          <text
            :x="PAD.l - 6"
            :y="PAD.t + ((t - 1) / 4) * PH + 3"
            text-anchor="end"
            class="text-[9.5px] font-mono fill-current color-faint"
          >
            {{ ((5 - t) * 25) }}%
          </text>
        </g>

        <polyline :points="accPts" fill="none" stroke="currentColor" stroke-opacity="0.3" stroke-dasharray="4 4" stroke-width="1.5" />
        <polyline :points="balAccPts" fill="none" stroke="#2F8A61" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
        <polyline :points="f1Pts" fill="none" stroke="#6D4AFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
        <circle v-if="balLast" :cx="balLast.x" :cy="balLast.y" r="3.5" fill="#2F8A61" />
        <circle v-if="f1Last" :cx="f1Last.x" :cy="f1Last.y" r="3.5" fill="#6D4AFF" />

        <text :x="PAD.l" :y="H - 6" class="text-[9.5px] font-mono fill-current color-faint">Epoch 1</text>
        <text :x="W - PAD.r" :y="H - 6" text-anchor="end" class="text-[9.5px] font-mono fill-current color-faint">
          Epoch {{ history.val_bal_acc.length }}
        </text>
      </svg>
    </div>
  </div>
</template>
