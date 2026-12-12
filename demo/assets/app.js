import * as api from './api.js'
import {renderTurns} from './messages.js'

const $ = selector => document.querySelector(selector)
const input = $('textarea'), search = $('#search'), profile = $('#profile')
const modes = document.querySelectorAll('[data-mode]')
let mode = 'brief', current = null, pending = null
const picker = $('#model')
let model, key, threads = [], examples = []

function save(items = threads) {
  try {
    localStorage.setItem(key, JSON.stringify(items))
    return true
  } catch {
    $('footer p').textContent = 'Your browser could not save this chat. Changes will be lost when you close the page.'
    return false
  }
}

const deleteDialog = $('#delete-chat')
deleteDialog.onclose = () => {
  $('#confirm-delete').onclick = null
  $('#delete-description strong').textContent = ''
}
$('#cancel-delete').onclick = () => deleteDialog.close()

function confirmDelete(item) {
  $('#delete-description strong').textContent = item.title
  $('#confirm-delete').onclick = () => {
    deleteDialog.close()
    const remaining = threads.filter(thread => thread !== item)
    if (!save(remaining)) return
    threads = remaining
    if (current === item) select(null)
    else sidebar()
  }
  deleteDialog.showModal()
}

function sidebar() {
  const nav = $('nav')
  nav.replaceChildren()
  for (const [label,items] of [['Recent chats',threads],['Examples',examples]]) {
    const matches = items.filter(t => t.title.toLowerCase().includes(search.value.trim().toLowerCase()))
    if (!matches.length) continue
    const heading = document.createElement('h2')
    heading.textContent = label
    nav.append(heading)
    for (const item of matches) {
      const button = document.createElement('button')
      button.textContent = button.title = item.title
      button.setAttribute('aria-current',item === current)
      button.onclick = () => select(item)
      if (items === examples) {
        nav.append(button)
        continue
      }
      const row = document.createElement('div')
      row.className = 'chat-row'
      const remove = document.createElement('button')
      remove.className = 'delete-chat'
      remove.title = 'Delete chat'
      remove.setAttribute('aria-label', 'Delete chat “' + item.title + '”')
      remove.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18M9 6V3h6v3M5 6l1 14a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1l1-14M10 10v7M14 10v7"/></svg>'
      remove.onclick = () => confirmDelete(item)
      row.append(button,remove)
      nav.append(row)
    }
  }
  if (!nav.childElementCount) nav.textContent = 'No matching chats'
}

function render(extra) {
  sidebar()
  for (const b of modes) {
    b.setAttribute('aria-pressed',b.dataset.mode === mode)
    b.disabled = model.modes.length === 1 || (!!pending && !current)
  }
  const turns = current?.branches[mode] || []
  $('main').classList.toggle('empty', !turns.length && !extra)
  $('#send').disabled = !!pending
  profile.disabled = !!model.profile || !!current || !!pending
  input.placeholder = profile.value === 'code' ? 'Ask a coding question' : 'Message Back-Briefing'
  renderTurns($('article'),extra ? [...turns,extra] : turns,mode,send)
}

function setInput(text) {
  input.value = text
  input.oninput()
}

// Only a thread's first question is shared. Each mode owns its own model context.
function select(thread, nextMode = thread?.mode || mode) {
  pending?.abort()
  pending = null
  document.body.classList.remove('drawer')
  mode = model.modes.includes(nextMode) ? nextMode : model.modes[0]
  current = thread
  profile.value = model.profile || thread?.profile || 'writing'
  setInput('')
  if (thread && !thread.branches[mode]) {
    send(thread.prompt)
  } else {
    if (thread) {
      thread.mode = mode
      if (threads.includes(thread)) save()
    }
    render()
    if (!thread) input.focus()
  }
}

async function send(prompt) {
  if (!key || pending || !prompt) return
  const controller = new AbortController()
  pending = controller
  const turns = current?.branches[mode] || []
  const task = profile.value
  setInput('')
  render({user:prompt})
  let reply
  try {
    reply = await api.chat(model.name,mode,task,turns,prompt,controller.signal)
  } catch (error) {
    if (controller.signal.aborted) return
    pending = null
    render({user:prompt,error:error.message})
    if (!input.value) setInput(prompt)
    return
  }
  if (controller.signal.aborted) return
  pending = null
  if (!current) {
    current = {title:prompt.slice(0,32), prompt, profile:task, branches:{}}
  } else if (examples.includes(current) && turns.length) {
    // Keep the canned examples reusable after a user follows up.
    current = {...current, branches:{...current.branches}}
  }
  current.branches[mode] = [...turns,{user:prompt,reply}]
  current.mode = mode
  if (!examples.includes(current)) {
    threads = [current, ...threads.filter(t => t !== current)]
    save()
  }
  render()
}

function selectModel(config, selected) {
  model = selected
  key = 'backbriefing.v1.' + (config.mock ? 'mock' : 'vllm.' + model.name)
  $('footer p').textContent = config.mock ? 'Demo mode · Responses are prewritten.' : model.name + ' · AI can make mistakes. Check important details.'
  for (const b of modes) {
    b.hidden = !model.modes.includes(b.dataset.mode)
    $(`[data-guide="${b.dataset.mode}"]`).hidden = b.hidden
  }
  $('.modes').hidden = false
  $('#mode-history').hidden = model.modes.length === 1
  try {
    threads = JSON.parse(localStorage.getItem(key) || '[]')
  } catch {
    threads = []
  }
  search.value = ''
  examples = config.examples.filter(item => !model.profile || item.profile === model.profile)
    .map(item => ({...item,branches:{}}))
  $('#samples').querySelectorAll('button').forEach(button => button.remove())
  for (const example of examples) {
    const button = document.createElement('button')
    button.textContent = example.title
    button.onclick = () => { $('#samples').hidden=true; select(example,mode) }
    $('#samples').append(button)
  }
  const draft = input.value
  const last = threads[0]
  mode = 'brief'
  if (!draft && last && model.modes.includes(last.mode)) select(last)
  else select(config.mock ? examples[0] : null)
  if (draft) setInput(draft)
}

function setup(config) {
  for (const item of config.models) {
    picker.add(new Option(item.label || item.name, item.name))
  }
  picker.hidden = config.models.length === 1
  picker.onchange = () => selectModel(config,config.models[picker.selectedIndex])
  $('#plus').disabled = false
  for (const b of modes) {
    b.onclick = () => {
      if (b.hidden || mode === b.dataset.mode) return
      if (current) {
        select(current,b.dataset.mode)
      } else if (!pending) {
        mode = b.dataset.mode
        render()
      }
    }
  }
  $('#new').onclick = () => select(null)
  selectModel(config,config.models[0])
}

$('#open').onclick = () => {
  document.body.classList.remove('folded')
  document.body.classList.add('drawer')
}
$('#shade').onclick = $('#close').onclick = () => {
  document.body.classList.remove('drawer')
  if (innerWidth > 900) document.body.classList.add('folded')
}
$('#find').onclick = () => { search.hidden=false; $('#find').hidden=true; search.focus() }
search.oninput = sidebar
search.onblur = () => { if (!search.value) { search.hidden=true; $('#find').hidden=false } }
for (const [trigger,menu] of [[$('#help'),$('#guide')],[$('#plus'),$('#samples')]]) {
  document.addEventListener('click', e => {
    if (trigger.contains(e.target)) menu.hidden = !menu.hidden
    else if (!menu.contains(e.target)) menu.hidden = true
    trigger.setAttribute('aria-expanded',!menu.hidden)
  })
}
profile.onchange = () => { render(); $('#samples').hidden = true }
input.oninput = () => {
  input.style.height = '36px'
  input.style.height = input.scrollHeight + 'px'
}
input.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault()
    $('form').requestSubmit()
  }
}
$('form').onsubmit = e => {
  e.preventDefault()
  send(input.value.trim())
}
api.config().then(setup).catch(error => { $('footer p').textContent = error.message })
