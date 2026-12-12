// Treat both model and user text as data. Only static templates contain HTML.
function textBlock(parent, text, className) {
  const block = document.createElement('div')
  block.className = className
  parent.append(block)
  for (const part of text.split(/(```[\s\S]*?```|\*\*[^*\n]+\*\*)/g)) {
    if (part.startsWith('```') && part.endsWith('```')) {
      const pre = document.createElement('pre')
      pre.textContent = part.slice(3,-3).replace(/^[\w+-]*\n/,'').trimEnd()
      block.append(pre)
    } else if (part.startsWith('**') && part.endsWith('**')) {
      const bold = document.createElement('strong')
      bold.textContent = part.slice(2,-2)
      block.append(bold)
    } else {
      block.append(part)
    }
  }
}

function renderBrief(section, reply) {
  const brief = reply.task_brief
  section.insertAdjacentHTML('beforeend', `
    <h1><svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6M8 12h8M8 16h6"/></svg>Task Brief</h1>`)
  textBlock(section, brief.progress, 'brief-text')
  section.insertAdjacentHTML('beforeend','<h2>Requirements checklist</h2><ul></ul>')
  for (const line of brief.checks) {
    const li = document.createElement('li')
    li.innerHTML = '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9.5"/><path d="m8 12 2.7 2.7L16 9.5"/></svg>'
    textBlock(li, line, 'brief-text')
    section.querySelector('ul').append(li)
  }
  section.insertAdjacentHTML('beforeend','<h2>Next step</h2>')
  textBlock(section, brief.next_step, 'brief-text')
  const details = document.createElement('details')
  details.innerHTML = `<summary><span class="more">View full response</span><span class="less">Hide full response</span><svg viewBox="0 0 24 24"><path d="m6 9 6 6 6-6"/></svg></summary>`
  textBlock(details, reply.full_response, 'answer')
  details.ontoggle = () => {
    if (details.open) details.scrollIntoView({block:'nearest'})
  }
  section.append(details)
}

export function renderTurns(article, turns, mode, send) {
  article.replaceChildren()
  for (const {user,reply,error} of turns) {
    const section = document.createElement('section')
    article.append(section)
    const bubble = document.createElement('p')
    bubble.className = 'user'
    bubble.textContent = user
    section.append(bubble)
    if (error) {
      textBlock(section, error, 'error')
    } else if (!reply) {
      section.insertAdjacentHTML('beforeend','<p class="status">Generating a response…</p>')
    } else if (reply.task_brief) {
      renderBrief(section, reply)
    } else {
      if (mode === 'brief') {
        section.insertAdjacentHTML('beforeend','<p class="status">The model returned an incomplete brief. Showing the original response.</p>')
      }
      textBlock(section, reply.content, 'answer')
      if (reply.suggestion && reply === turns.at(-1).reply) {
        section.insertAdjacentHTML('beforeend','<div class="choices"><button class="choice"></button></div>')
        const button = section.querySelector('.choice')
        button.textContent = reply.suggestion
        button.onclick = () => send(reply.suggestion)
      }
    }
  }
  if (!turns.length) article.innerHTML = '<h1>How can I help you today?</h1>'
  article.lastElementChild.scrollIntoView({block:'start'})
}
