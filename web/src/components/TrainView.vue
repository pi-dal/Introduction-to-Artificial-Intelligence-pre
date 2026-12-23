<script setup lang="ts">
import ActionButton from '@antfu/design/components/Action/ActionButton.vue'
import DisplayBadge from '@antfu/design/components/Display/DisplayBadge.vue'
import DisplayBytes from '@antfu/design/components/Display/DisplayBytes.vue'
import DisplayFilePath from '@antfu/design/components/Display/DisplayFilePath.vue'
import DisplayKeyValue from '@antfu/design/components/Display/DisplayKeyValue.vue'
import DisplayNumber from '@antfu/design/components/Display/DisplayNumber.vue'
import DisplayProgressBar from '@antfu/design/components/Display/DisplayProgressBar.vue'
import FeedbackTip from '@antfu/design/components/Feedback/FeedbackTip.vue'
import FormField from '@antfu/design/components/Form/FormField.vue'
import FormNumberInput from '@antfu/design/components/Form/FormNumberInput.vue'
import FormSelect from '@antfu/design/components/Form/FormSelect.vue'
import FormSwitch from '@antfu/design/components/Form/FormSwitch.vue'
import FormTextInput from '@antfu/design/components/Form/FormTextInput.vue'
import LayoutScrollArea from '@antfu/design/components/Layout/LayoutScrollArea.vue'
import { computed, onMounted, onUnmounted, reactive, shallowRef } from 'vue'
import type { TrainState } from '../types'
import TrainingCurvesSvg from './TrainingCurvesSvg.vue'

const emit = defineEmits<{
  checkpointsUpdated: []
}>()

const form = reactive({
  exp_name: 'BioLab_CBAM_Live',
  model_name: 'cbam_cellnet',
  modality: 'full',
  activation: 'gelu',
  loss_name: 'cyclic',
  optimizer: 'adamw',
  lr: 0.001,
  batch_size: '128',
  epochs: 8,
  augment: true,
  balanced_sampling: true,
})

const state = shallowRef<TrainState | null>(null)
const notice = shallowRef('')
const noticeType = shallowRef<'info' | 'error'>('info')
const busy = shallowRef(false)
let pollTimer: number | null = null

const modelOptions = [
  { value: 'simple_cnn', label: 'SimpleCNN' },
  { value: 'bio_cnn', label: 'BioCNN 残差' },
  { value: 'cbam_cellnet', label: 'CBAM-CellNet' },
  { value: 'resnet18', label: 'ResNet-18' },
]
const modalityOptions = [
  { value: 'full', label: '全通道 3ch' },
  { value: 'label_free', label: '无标记 2ch' },
]
const actOptions = [
  { value: 'gelu', label: 'GELU' },
  { value: 'relu', label: 'ReLU' },
  { value: 'leaky_relu', label: 'LeakyReLU' },
]
const lossOptions = [
  { value: 'cyclic', label: 'Cyclic 闭环' },
  { value: 'weighted_ce', label: '加权 CE' },
  { value: 'ce', label: '标准 CE' },
]
const optOptions = [
  { value: 'adamw', label: 'AdamW' },
  { value: 'adam', label: 'Adam' },
  { value: 'sgd', label: 'SGD' },
]
const bsOptions = [
  { value: '64', label: '64' },
  { value: '128', label: '128' },
  { value: '256', label: '256' },
]

const statusColor = computed(() => {
  const s = state.value?.status ?? 'idle'
  if (s === 'running')
    return 'emerald'
  if (s === 'paused')
    return 'amber'
  if (s === 'error')
    return 'red'
  return false
})

const progressRatio = computed(() => {
  const st = state.value
  if (!st || !st.total_epochs)
    return 0
  return Math.min(1, st.current_epoch / st.total_epochs)
})

function buildPayload() {
  return {
    ...form,
    batch_size: Number(form.batch_size),
  }
}

async function refreshStatus() {
  try {
    const res = await fetch('/api/train/status')
    if (res.ok)
      state.value = await res.json()
  }
  catch {
    // 静默忽略短暂网络抖动
  }
}

async function sendAction(endpoint: string, withBody = false) {
  busy.value = true
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: withBody ? { 'Content-Type': 'application/json' } : undefined,
      body: withBody ? JSON.stringify(buildPayload()) : undefined,
    })
    const data = await res.json().catch(() => ({ detail: res.statusText }))
    if (!res.ok) {
      noticeType.value = 'error'
      notice.value = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || '请求失败')
      return
    }
    noticeType.value = 'info'
    notice.value = data.message || ''
    if (data.state)
      state.value = data.state
    emit('checkpointsUpdated')
  }
  catch (e) {
    noticeType.value = 'error'
    notice.value = e instanceof Error ? e.message : String(e)
  }
  finally {
    busy.value = false
  }
}

onMounted(() => {
  refreshStatus()
  pollTimer = window.setInterval(refreshStatus, 2200)
})

onUnmounted(() => {
  if (pollTimer !== null)
    window.clearInterval(pollTimer)
})
</script>

<template>
  <div class="grid gap-5 lg:grid-cols-[350px_1fr] items-start">
    <!-- Left Hyperparameter & State Machine Control -->
    <aside class="p-4 bio-surface flex flex-col gap-3.5">
      <div class="flex items-center justify-between">
        <h2 class="text-sm font-medium color-base flex gap-2 items-center">
          <span class="i-ph:sliders-horizontal-duotone color-active text-base" />
          训练超参数与状态机
        </h2>
        <DisplayBadge
          :text="state?.status ?? 'idle'"
          :color="statusColor"
        />
      </div>

      <FormField label="实验名称 (断点目录名)">
        <FormTextInput v-model="form.exp_name" icon="i-ph:flask-duotone" />
      </FormField>

      <div class="grid grid-cols-2 gap-2.5">
        <FormField label="CNN 架构">
          <FormSelect v-model="form.model_name" :options="modelOptions" class="w-full" />
        </FormField>
        <FormField label="光学模态">
          <FormSelect v-model="form.modality" :options="modalityOptions" class="w-full" />
        </FormField>
      </div>

      <div class="grid grid-cols-2 gap-2.5">
        <FormField label="激活函数">
          <FormSelect v-model="form.activation" :options="actOptions" class="w-full" />
        </FormField>
        <FormField label="损失函数">
          <FormSelect v-model="form.loss_name" :options="lossOptions" class="w-full" />
        </FormField>
      </div>

      <div class="grid grid-cols-2 gap-2.5">
        <FormField label="优化器">
          <FormSelect v-model="form.optimizer" :options="optOptions" class="w-full" />
        </FormField>
        <FormField label="Batch Size">
          <FormSelect v-model="form.batch_size" :options="bsOptions" class="w-full" />
        </FormField>
      </div>

      <div class="grid grid-cols-2 gap-2.5">
        <FormField label="学习率">
          <FormNumberInput v-model="form.lr" :min="0.0001" :max="0.05" :step="0.0002" />
        </FormField>
        <FormField label="训练轮数">
          <FormNumberInput v-model="form.epochs" :min="2" :max="30" :step="1" />
        </FormField>
      </div>

      <div class="flex flex-wrap gap-4 py-1">
        <FormSwitch v-model="form.augment" label="旋转 / 翻转增强" />
        <FormSwitch v-model="form.balanced_sampling" label="长尾温和采样" />
      </div>

      <!-- 4-State Action Controls -->
      <div class="grid grid-cols-2 gap-2 pt-1">
        <ActionButton
          variant="primary"
          icon="i-ph:play-duotone"
          :loading="busy"
          class="justify-center"
          @click="sendAction('/api/train/start', true)"
        >
          从头开始
        </ActionButton>
        <ActionButton
          variant="action"
          icon="i-ph:pause-duotone"
          class="justify-center"
          @click="sendAction('/api/train/pause')"
        >
          暂停并存盘
        </ActionButton>
        <ActionButton
          variant="action"
          icon="i-ph:fast-forward-duotone"
          class="justify-center"
          @click="sendAction('/api/train/resume', true)"
        >
          恢复续训
        </ActionButton>
        <ActionButton
          variant="action"
          icon="i-ph:stop-duotone"
          class="justify-center"
          @click="sendAction('/api/train/stop')"
        >
          停止训练
        </ActionButton>
      </div>

      <FeedbackTip
        v-if="notice"
        :type="noticeType"
        :icon="noticeType === 'error' ? 'i-ph:warning-circle-duotone' : 'i-ph:info-duotone'"
      >
        {{ notice }}
      </FeedbackTip>
    </aside>

    <!-- Right Live Telemetry, Curves, Checkpoints & Log Stream -->
    <section class="flex flex-col gap-4">
      <div class="p-4 bio-surface flex flex-col gap-3">
        <div class="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <DisplayKeyValue label="当前进度" orientation="stacked">
            {{ state?.current_epoch ?? 0 }} / {{ state?.total_epochs ?? form.epochs }}
          </DisplayKeyValue>
          <DisplayKeyValue label="最优综合分" orientation="stacked">
            <span class="color-active">
              <DisplayNumber :value="state?.best_score ?? 0" :options="{ minimumFractionDigits: 4, maximumFractionDigits: 4 }" />
            </span>
          </DisplayKeyValue>
          <DisplayKeyValue label="最小验证误差" orientation="stacked">
            <span v-if="state?.best_val_loss != null">
              <DisplayNumber :value="state.best_val_loss" :options="{ minimumFractionDigits: 4, maximumFractionDigits: 4 }" />
            </span>
            <span v-else class="color-faint">-</span>
          </DisplayKeyValue>
          <DisplayKeyValue label="计算设备" orientation="stacked">
            <DisplayBadge :text="state?.device ?? 'mps'" color="teal" />
          </DisplayKeyValue>
        </div>

        <DisplayProgressBar :value="progressRatio" :height="6" label="训练轮次进度" />
      </div>

      <!-- Dual Live Training Curves -->
      <div class="p-4 bio-surface">
        <TrainingCurvesSvg
          :history="state?.history ?? { train_loss: [], val_loss: [], val_acc: [], val_bal_acc: [], val_macro_f1: [] }"
        />
      </div>

      <!-- 4 Checkpoint Artifacts -->
      <div class="p-4 bio-surface flex flex-col gap-2.5">
        <h3 class="text-xs font-medium color-base">
          自动断点持久化状态 (last.pt / best.pt / best_loss.pt / paused.pt)
        </h3>
        <div class="grid sm:grid-cols-2 gap-2">
          <div
            v-for="ck in state?.saved_checkpoints ?? []"
            :key="ck.name"
            class="px-3 py-2 bio-well flex gap-2 items-center justify-between"
          >
            <DisplayFilePath :path="ck.path" class="text-xs truncate" />
            <div class="flex shrink-0 gap-1.5 items-center">
              <DisplayBytes v-if="ck.exists" :bytes="ck.size_bytes" class="text-micro color-muted" />
              <DisplayBadge
                :text="ck.exists ? '已落盘' : '待生成'"
                :color="ck.exists ? 'emerald' : false"
              />
            </div>
          </div>
        </div>
      </div>

      <!-- Live Logs -->
      <div class="bio-surface overflow-hidden">
        <div class="px-4 py-2 border-b border-base flex items-center justify-between">
          <span class="text-xs font-medium color-base">实时训练日志</span>
          <ActionButton size="sm" variant="text" icon="i-ph:arrows-clockwise-duotone" @click="refreshStatus">
            刷新
          </ActionButton>
        </div>
        <LayoutScrollArea class="h-40 p-3 bg-sunken">
          <pre v-if="state?.logs?.length" class="text-xs font-mono color-muted leading-relaxed whitespace-pre-wrap">{{ state.logs.join('\n') }}</pre>
          <p v-else class="text-xs font-mono color-faint">
            等待启动训练会话。可点击左侧「从头开始」测试暂停保存 paused.pt 与断点续训。
          </p>
        </LayoutScrollArea>
      </div>
    </section>
  </div>
</template>
