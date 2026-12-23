<script setup lang="ts">
import ActionButton from '@antfu/design/components/Action/ActionButton.vue'
import DisplayBadge from '@antfu/design/components/Display/DisplayBadge.vue'
import DisplayDuration from '@antfu/design/components/Display/DisplayDuration.vue'
import DisplayKeyValue from '@antfu/design/components/Display/DisplayKeyValue.vue'
import DisplayNumber from '@antfu/design/components/Display/DisplayNumber.vue'
import DisplayProgressBar from '@antfu/design/components/Display/DisplayProgressBar.vue'
import FeedbackEmptyState from '@antfu/design/components/Feedback/FeedbackEmptyState.vue'
import FeedbackLoading from '@antfu/design/components/Feedback/FeedbackLoading.vue'
import FeedbackTip from '@antfu/design/components/Feedback/FeedbackTip.vue'
import FormField from '@antfu/design/components/Form/FormField.vue'
import FormNumberInput from '@antfu/design/components/Form/FormNumberInput.vue'
import FormSegmentedControl from '@antfu/design/components/Form/FormSegmentedControl.vue'
import FormSelect from '@antfu/design/components/Form/FormSelect.vue'
import LayoutSeparator from '@antfu/design/components/Layout/LayoutSeparator.vue'
import { computed, onMounted, shallowRef, useTemplateRef, watch } from 'vue'
import type { CheckpointInfo, InferResult, PhaseInfo, SampleItem } from '../types'
import LivingCycleRing from './LivingCycleRing.vue'

const props = defineProps<{
  phases: PhaseInfo[]
  checkpoints: CheckpointInfo[]
  samples: SampleItem[]
}>()

const emit = defineEmits<{
  goTrain: []
}>()

const fileInput = useTemplateRef<HTMLInputElement>('fileInput')
const selectedCkpt = shallowRef('')
const selectedSampleId = shallowRef('Metaphase')
const uploadedFile = shallowRef<File | null>(null)
const uploadedPreviewUrl = shallowRef('')
const mcSamples = shallowRef(12)
const entropyThresh = shallowRef(0.95)
const activeChannel = shallowRef<'gradcam' | 'composite' | 'ch3_bf' | 'ch6_df' | 'ch4_pi'>('gradcam')
const isLoading = shallowRef(false)
const errorMsg = shallowRef('')
const result = shallowRef<InferResult | null>(null)
let inferAbort: AbortController | null = null

const hasLabelFreeCkpt = computed(() => props.checkpoints.some(c => c.modality === 'label_free' && c.file === 'best.pt'))
const hasFullCkpt = computed(() => props.checkpoints.some(c => c.modality === 'full' && c.file === 'best.pt'))

const ckptOptions = computed(() =>
  props.checkpoints.map(c => ({
    value: c.id,
    label: `${c.exp} · ${c.modality === 'label_free' ? '2ch' : '3ch'}`,
  })),
)

const channelOptions = computed(() => [
  { value: 'gradcam', label: 'Grad-CAM' },
  { value: 'composite', label: '合成' },
  { value: 'ch3_bf', label: '明场' },
  { value: 'ch6_df', label: '暗场' },
  {
    value: 'ch4_pi',
    label: result.value?.virtual_stain ? '虚拟染色' : '核荧光',
    disabled: result.value?.modality === 'label_free' && !result.value?.virtual_stain,
  },
])

const activeStageImage = computed(() => {
  if (!result.value)
    return uploadedPreviewUrl.value || ''
  return result.value.views[activeChannel.value] || result.value.views.composite
})

const selectedModality = computed(() => {
  const found = props.checkpoints.find(c => c.id === selectedCkpt.value)
  return found?.modality ?? 'full'
})

watch(
  () => props.checkpoints,
  (list) => {
    if (!selectedCkpt.value && list.length > 0)
      selectedCkpt.value = list[0].id
  },
  { immediate: true },
)

async function runInfer() {
  if (!selectedCkpt.value)
    return
  if (inferAbort)
    inferAbort.abort()
  const controller = new AbortController()
  inferAbort = controller
  isLoading.value = true
  errorMsg.value = ''
  try {
    const fd = new FormData()
    fd.append('ckpt', selectedCkpt.value)
    fd.append('mc_samples', String(mcSamples.value))
    fd.append('entropy_thresh', String(entropyThresh.value))
    if (uploadedFile.value)
      fd.append('file', uploadedFile.value)
    else
      fd.append('sample_id', selectedSampleId.value)

    const res = await fetch('/api/infer', { method: 'POST', body: fd, signal: controller.signal })
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }))
      throw new Error(err.detail || '推理请求失败')
    }
    const data: InferResult = await res.json()
    if (controller.signal.aborted)
      return
    result.value = data
    if (data.modality === 'label_free' && !data.virtual_stain && activeChannel.value === 'ch4_pi')
      activeChannel.value = 'gradcam'
  }
  catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError')
      return
    errorMsg.value = e instanceof Error ? e.message : String(e)
  }
  finally {
    if (inferAbort === controller)
      isLoading.value = false
  }
}

function selectSample(id: string) {
  uploadedFile.value = null
  uploadedPreviewUrl.value = ''
  selectedSampleId.value = id
  runInfer()
}

function onFilePicked(ev: Event) {
  const input = ev.target as HTMLInputElement
  const f = input.files?.[0]
  if (!f)
    return
  uploadedFile.value = f
  uploadedPreviewUrl.value = URL.createObjectURL(f)
  runInfer()
}

function triggerUpload() {
  fileInput.value?.click()
}

function quickSwitchModality(target: 'full' | 'label_free') {
  const match = props.checkpoints.find(c => c.modality === target && c.file === 'best.pt')
  if (match && match.id !== selectedCkpt.value) {
    selectedCkpt.value = match.id
    runInfer()
  }
}

onMounted(() => {
  if (selectedCkpt.value)
    runInfer()
})
</script>

<template>
  <div class="grid gap-5 lg:grid-cols-[340px_1fr] items-start">
    <!-- Left Specimen & Optical Controls -->
    <aside class="p-4 bio-surface flex flex-col gap-4">
      <div class="flex items-center justify-between">
        <h2 class="text-sm font-medium color-base flex gap-2 items-center">
          <span class="i-ph:aperture-duotone color-active text-base" />
          细胞标本与模型配置
        </h2>
        <DisplayBadge
          :text="selectedModality === 'label_free' ? '2ch 零染色' : '3ch 染色参照'"
          :color="selectedModality === 'label_free' ? 'emerald' : 'amber'"
        />
      </div>

      <!-- Signature Living Cell Cycle Ring -->
      <div class="p-2 bio-well">
        <LivingCycleRing
          :phases="phases"
          :active-phase="selectedSampleId"
          :predicted-phase="result?.pred_name"
          :warn-flag="result?.warn_flag"
          @select="selectSample"
        />
      </div>

      <!-- Specimen Thumbnail Strip (7 Real Phases + OOD Artifact) -->
      <div>
        <div class="mb-2 flex items-center justify-between">
          <span class="text-xs color-muted">测试集真实样本与 OOD 质控</span>
          <ActionButton
            size="sm"
            variant="text"
            icon="i-ph:upload-simple-duotone"
            @click="triggerUpload"
          >
            上传图像
          </ActionButton>
          <input
            ref="fileInput"
            type="file"
            accept="image/*"
            class="hidden"
            @change="onFilePicked"
          >
        </div>

        <div class="grid grid-cols-4 gap-1.5">
          <button
            v-for="s in samples"
            :key="s.id"
            type="button"
            class="p-1.5 border rounded-lg transition flex flex-col gap-1 items-center cursor-pointer"
            :class="selectedSampleId === s.id && !uploadedFile
              ? 'border-active bg-active color-active'
              : 'border-base bg-sunken hover:bg-hover color-muted'"
            @click="selectSample(s.id)"
          >
            <img
              :src="s.preview"
              :alt="s.cn"
              class="rounded h-11 w-11 object-cover"
            >
            <span class="text-micro font-mono truncate max-w-full">
              {{ s.is_ood ? 'OOD' : s.name.slice(0, 4) }}
            </span>
          </button>
        </div>
      </div>

      <LayoutSeparator />

      <!-- Model & Bayesian Settings -->
      <div class="flex flex-col gap-3">
        <FormField label="推理模型权重">
          <FormSelect
            v-model="selectedCkpt"
            :options="ckptOptions"
            class="w-full"
            @update:model-value="runInfer"
          />
        </FormField>

        <div class="flex gap-1.5">
          <ActionButton
            size="sm"
            variant="action"
            class="flex-1 justify-center"
            :disabled="!hasLabelFreeCkpt"
            :class="selectedModality === 'label_free' && hasLabelFreeCkpt ? 'btn-action-active' : ''"
            @click="quickSwitchModality('label_free')"
          >
            M6 不染色最优
          </ActionButton>
          <ActionButton
            size="sm"
            variant="action"
            class="flex-1 justify-center"
            :disabled="!hasFullCkpt"
            :class="selectedModality === 'full' && hasFullCkpt ? 'btn-action-active' : ''"
            @click="quickSwitchModality('full')"
          >
            M4 染色参照
          </ActionButton>
        </div>

        <div class="grid grid-cols-2 gap-2.5">
          <FormField label="MC 采样次数">
            <FormNumberInput v-model="mcSamples" :min="4" :max="25" :step="1" />
          </FormField>
          <FormField label="拒识熵阈值">
            <FormNumberInput v-model="entropyThresh" :min="0.3" :max="1.6" :step="0.05" />
          </FormField>
        </div>

        <ActionButton
          variant="primary"
          icon="i-ph:sparkle-duotone"
          :loading="isLoading"
          class="w-full justify-center py-2"
          @click="runInfer"
        >
          执行单细胞周期与 Grad-CAM 诊断
        </ActionButton>
      </div>
    </aside>

    <!-- Right Microscope Stage & Diagnostic Panel -->
    <section class="flex flex-col gap-4">
      <FeedbackTip v-if="errorMsg" type="error" icon="i-ph:warning-circle-duotone">
        {{ errorMsg }}
      </FeedbackTip>

      <!-- Top Stage: Optical Chamber + Diagnostic Metrics -->
      <div class="p-5 bio-surface grid gap-5 xl:grid-cols-[324px_1fr] items-start">
        <!-- Optical Microscope Viewport -->
        <div class="flex flex-col gap-3 min-w-0">
          <div class="flex gap-2 items-center justify-between min-w-0">
            <span class="text-xs color-muted font-mono truncate">
              {{ result?.source_label || '光学载物台' }}
            </span>
            <DisplayBadge
              v-if="result?.ground_truth"
              :text="`真实: ${result.ground_truth}`"
              :color="false"
              class="shrink-0 whitespace-nowrap"
            />
          </div>

          <div class="stage-viewport relative rounded-xl border border-base overflow-hidden bg-[#0b100d] flex items-center justify-center aspect-square">
            <img
              v-if="activeStageImage"
              :src="activeStageImage"
              alt="细胞显微通道视图"
              class="h-full w-full object-contain transition-opacity duration-200"
              :class="isLoading ? 'op40' : 'op100'"
            >
            <div v-if="isLoading" class="inset-0 absolute flex items-center justify-center bg-black/30">
              <FeedbackLoading />
            </div>
            <!-- 精密显微视场四角标尺 -->
            <span class="pointer-events-none top-2.5 left-2.5 h-3 w-3 border-t-1.5 border-l-1.5 border-primary-400/60 absolute" />
            <span class="pointer-events-none top-2.5 right-2.5 h-3 w-3 border-t-1.5 border-r-1.5 border-primary-400/60 absolute" />
            <span class="pointer-events-none bottom-2.5 left-2.5 h-3 w-3 border-b-1.5 border-l-1.5 border-primary-400/60 absolute" />
            <span class="pointer-events-none bottom-2.5 right-2.5 h-3 w-3 border-b-1.5 border-r-1.5 border-primary-400/60 absolute" />
            <span class="pointer-events-none bottom-2.5 right-4 text-micro font-mono text-white/70 absolute">
              66 × 66 px · IFC
            </span>
          </div>

          <FormSegmentedControl
            v-model="activeChannel"
            :options="channelOptions"
            class="w-full"
          />

          <!-- Multi-channel quick strip -->
          <div v-if="result" class="grid grid-cols-4 gap-1.5">
            <button
              v-for="ch in [
                { key: 'ch3_bf', label: 'Ch3 明场', src: result.views.ch3_bf },
                { key: 'ch6_df', label: 'Ch6 暗场', src: result.views.ch6_df },
                { key: 'ch4_pi', label: result.virtual_stain ? 'AI 虚拟荧光' : 'Ch4 核荧光', src: result.views.ch4_pi },
                { key: 'gradcam', label: 'Grad-CAM', src: result.views.gradcam },
              ]"
              :key="ch.key"
              type="button"
              class="p-1 border rounded-md transition flex flex-col gap-1 items-center cursor-pointer"
              :class="activeChannel === ch.key ? 'border-active bg-active' : 'border-base bg-sunken hover:bg-hover'"
              @click="activeChannel = ch.key as any"
            >
              <img :src="ch.src" :alt="ch.label" class="rounded h-12 w-full object-cover bg-black">
              <span class="text-micro color-muted">{{ ch.label }}</span>
            </button>
          </div>
        </div>

        <!-- Diagnostic Readout & 7-Phase Distribution -->
        <div class="flex flex-col gap-4">
          <template v-if="result">
            <!-- Quality Gate Banner -->
            <FeedbackTip
              :type="result.warn_flag ? 'warning' : 'success'"
              :icon="result.warn_flag ? 'i-ph:warning-circle-duotone' : 'i-ph:check-circle-duotone'"
            >
              <div class="flex flex-wrap gap-2 items-center justify-between">
                <span class="font-medium">
                  {{ result.warn_flag
                    ? '贝叶斯不确定性预警: 疑似周期过渡边界或成像伪影，建议人工镜检复核'
                    : `高置信度自动判读通过: ${result.pred_cn}` }}
                </span>
                <DisplayBadge
                  :text="result.warn_flag ? '拦截复核' : '自动放行'"
                  :color="result.warn_flag ? 'amber' : 'emerald'"
                />
              </div>
            </FeedbackTip>

            <!-- Compact Measurement Strip -->
            <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 p-3.5 bio-well">
              <DisplayKeyValue label="预测细胞周期" orientation="stacked" :mono="false">
                <span class="text-base font-medium color-active">{{ result.pred_name }}</span>
              </DisplayKeyValue>
              <DisplayKeyValue label="最高置信度" orientation="stacked">
                <DisplayNumber :value="result.max_conf * 100" suffix="%" :options="{ maximumFractionDigits: 1 }" />
              </DisplayKeyValue>
              <DisplayKeyValue label="预测香农熵 H" orientation="stacked">
                <span :class="result.warn_flag ? 'color-scale-critical' : 'color-scale-low'">
                  <DisplayNumber :value="result.entropy" :options="{ minimumFractionDigits: 3, maximumFractionDigits: 3 }" />
                </span>
              </DisplayKeyValue>
              <DisplayKeyValue label="MC-Dropout 耗时" orientation="stacked">
                <DisplayDuration :ms="result.elapsed_ms" colorize />
              </DisplayKeyValue>
            </div>

            <!-- 7-Phase Probability Bars -->
            <div class="flex flex-col gap-2">
              <div class="flex items-center justify-between">
                <h3 class="text-xs font-medium color-muted">
                  七期有丝分裂概率分布 (MC-Dropout {{ result.mc_samples }} 次采样)
                </h3>
                <span class="text-micro font-mono color-faint">阈值 H &gt; {{ result.entropy_thresh.toFixed(2) }}</span>
              </div>

              <div class="flex flex-col gap-2">
                <div
                  v-for="item in result.probs"
                  :key="item.name"
                  class="grid grid-cols-[88px_1fr_54px] gap-2.5 items-center"
                >
                  <div class="flex gap-1.5 items-center">
                    <span
                      class="rounded-full shrink-0 h-2 w-2"
                      :style="{ backgroundColor: item.color }"
                    />
                    <span
                      class="text-xs font-mono truncate"
                      :class="item.index === result.pred_idx ? 'color-base font-medium' : 'color-muted'"
                    >
                      {{ item.name }}
                    </span>
                  </div>

                  <DisplayProgressBar
                    :value="item.prob"
                    :height="8"
                    :color="item.color"
                    :label="item.name"
                  />

                  <span
                    class="text-xs font-mono text-right tabular-nums"
                    :class="item.index === result.pred_idx ? 'color-active font-medium' : 'color-muted'"
                  >
                    {{ (item.prob * 100).toFixed(1) }}%
                  </span>
                </div>
              </div>
            </div>

            <LayoutSeparator />

            <!-- Biological Morphology Note -->
            <div class="p-3.5 bio-well flex flex-col gap-1.5">
              <div class="flex items-center justify-between">
                <span class="text-xs font-medium color-base flex gap-1.5 items-center">
                  <span class="i-ph:dna-duotone color-active" />
                  细胞周期生物学形态解析 · {{ result.pred_cn }}
                </span>
                <DisplayBadge
                  :text="result.virtual_stain ? '零染色纯自然光 · 实时 AI 虚拟荧光' : (result.modality === 'label_free' ? '仅明场 + 暗场' : '明场 + 暗场 + PI 核荧光')"
                  :color="false"
                />
              </div>
              <p class="text-compact color-muted leading-relaxed">
                {{ result.biology_card }}
              </p>
            </div>
          </template>

          <div v-else-if="checkpoints.length === 0" class="py-10 flex flex-col items-center justify-center gap-3">
            <FeedbackEmptyState
              icon="i-ph:download-simple-duotone"
              title="尚未检测到本地模型权重"
              description="请先在终端运行 uv run python scripts/download_weights.py 拉取预训练权重，或前往「模型控训状态机」现场训练。"
            />
            <ActionButton variant="primary" icon="i-ph:sliders-horizontal-duotone" @click="emit('goTrain')">
              前往模型控训状态机
            </ActionButton>
          </div>

          <div v-else class="py-20 flex items-center justify-center">
            <FeedbackLoading />
          </div>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.stage-viewport {
  box-shadow: 0 0 0 1px var(--bio-reticle), 0 12px 32px -12px var(--bio-glow);
}
</style>
