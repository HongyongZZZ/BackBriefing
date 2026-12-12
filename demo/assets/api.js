async function request(path, options) {
  let response
  try {
    response = await fetch(path,options)
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new Error('Could not reach the chat server. Check that it is running.')
  }
  if (response.status === 422) throw new Error('Invalid request. Try a shorter message or start a new chat.')
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(data.detail || 'Chat is temporarily unavailable. Please try again.')
  }
  return response.json()
}

export const config = () => request('/api/config')

export function chat(mode, profile, turns, prompt, signal) {
  const messages = turns.flatMap(({user,reply}) => [
    {role:'user',content:user},
    {role:'assistant',content:reply.content}
  ])
  messages.push({role:'user',content:prompt})
  return request('/api/chat', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({mode,profile,messages}),
    signal
  })
}
