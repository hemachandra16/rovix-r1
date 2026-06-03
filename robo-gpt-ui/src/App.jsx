import { useState, useCallback, useEffect } from 'react';
import { onAuthStateChanged } from 'firebase/auth';
import { collection, query, orderBy, onSnapshot, addDoc, serverTimestamp, doc, updateDoc, arrayUnion } from 'firebase/firestore';
import { auth, db } from './firebase/config';
import Sidebar from './components/Sidebar';
import Topbar from './components/Topbar';
import ChatPage from './pages/ChatPage';
import LoginPage from './pages/LoginPage';
import ROSPage from './pages/ROSPage';
import CADPage from './pages/CADPage';
import SimPage from './pages/SimPage';

const API_URL = `${import.meta.env.VITE_API_URL || 'http://localhost:8000'}/api/chat`;

export default function App() {
  const [user, setUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [conversations, setConversations] = useState([]);
  const [currentChatId, setCurrentChatId] = useState(null);

  const [messages, setMessages] = useState([]);
  const [isTyping, setIsTyping] = useState(false);
  const [activeMode, setActiveMode] = useState('chat');
  const [sidebarOpen, setSidebarOpen] = useState(
    typeof window !== 'undefined' && window.innerWidth >= 1024
  );
  const [isMobile, setIsMobile] = useState(
    typeof window !== 'undefined' && window.innerWidth < 1024
  );

  useEffect(() => {
    const unsub = onAuthStateChanged(auth, (u) => {
      setUser(u);
      setAuthLoading(false);
    });
    return () => unsub();
  }, []);

  useEffect(() => {
    if (!user) {
      setConversations([]);
      setCurrentChatId(null);
      return;
    }
    const q = query(collection(db, `users/${user.uid}/conversations`), orderBy('createdAt', 'desc'));
    const unsub = onSnapshot(q, (snapshot) => {
      const convos = snapshot.docs.map(doc => ({ id: doc.id, ...doc.data() }));
      setConversations(convos);
    });
    return () => unsub();
  }, [user]);

  // Sync messages state when the current chat changes
  useEffect(() => {
    if (currentChatId) {
      const chat = conversations.find(c => c.id === currentChatId);
      if (chat && chat.messages) {
        setMessages(chat.messages);
      }
    } else {
      setMessages([]);
    }
  }, [currentChatId, conversations]);

  useEffect(() => {
    const handleResize = () => setIsMobile(window.innerWidth < 1024);
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);



  const handleSend = useCallback(async (text) => {
    setMessages(p => [...p, { role: 'user', content: text }]);
    setIsTyping(true);

    let activeChatId = currentChatId;

    if (!activeChatId && user) {
      const docRef = await addDoc(collection(db, `users/${user.uid}/conversations`), {
        title: text.split(' ').slice(0, 5).join(' ') + (text.split(' ').length > 5 ? '...' : ''),
        createdAt: serverTimestamp(),
        messages: []
      });
      activeChatId = docRef.id;
      setCurrentChatId(activeChatId);
    }

    if (activeChatId && user) {
      const chatRef = doc(db, `users/${user.uid}/conversations`, activeChatId);
      const userMsg = { role: 'user', content: text, timestamp: Date.now() };
      await updateDoc(chatRef, { messages: arrayUnion(userMsg) });
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 200000); // 200s — DeepSeek can be slow

    try {
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text }),
        signal: controller.signal,
      });
      clearTimeout(timeoutId);
      if (!res.ok) throw new Error(`Server error: ${res.status}`);
      const data = await res.json();
      if (!data || !data.reply) {
        console.error('Invalid API response — missing reply field:', data);
        const errReply = '⚠️ **Received an empty response from the backend.**\n\nThe server replied but returned no content. Check the backend logs for details.';
        setMessages(p => [...p, { role: 'assistant', content: errReply }]);
        if (activeChatId && user) {
          const chatRef = doc(db, `users/${user.uid}/conversations`, activeChatId);
          await updateDoc(chatRef, { messages: arrayUnion({ role: 'assistant', content: errReply, timestamp: Date.now() }) });
        }
        return;
      }

      setMessages(p => [...p, { role: 'assistant', content: data.reply }]);
      if (activeChatId && user) {
        const chatRef = doc(db, `users/${user.uid}/conversations`, activeChatId);
        await updateDoc(chatRef, { messages: arrayUnion({ role: 'assistant', content: data.reply, timestamp: Date.now() }) });
      }
    } catch (err) {
      clearTimeout(timeoutId);
      const isTimeout = err.name === 'AbortError';
      const errMsg = isTimeout
        ? `⏱️ **Response timed out.**\n\nThe DeepSeek model is still processing — it can take up to 5 minutes for complex robotics questions. Please try again, or rephrase your question.`
        : `⚠️ **Could not reach backend.**\n\nMake sure the backend is running:\n\`\`\`\npython -m uvicorn backend.main:app --reload\n\`\`\`\n\n_Error: ${err.message}_`;
      setMessages(p => [...p, { role: 'assistant', content: errMsg }]);
      if (activeChatId && user) {
        const chatRef = doc(db, `users/${user.uid}/conversations`, activeChatId);
        await updateDoc(chatRef, { messages: arrayUnion({ role: 'assistant', content: errMsg, timestamp: Date.now() }) });
      }
    } finally {
      setIsTyping(false);
    }
  }, [currentChatId, user]);


  const handleNewChat = useCallback(async () => {
    if (!user) return;
    try {
      const docRef = await addDoc(collection(db, `users/${user.uid}/conversations`), {
        title: 'New Chat',
        createdAt: serverTimestamp(),
        messages: []
      });
      setCurrentChatId(docRef.id);
      setMessages([]);
      setIsTyping(false);
    } catch (err) {
      console.error('Error creating new chat', err);
    }
  }, [user]);

  const handleSignOut = useCallback(() => {
    auth.signOut();
  }, []);

  if (authLoading) return <div style={{ height: '100dvh', background: '#08090a' }}></div>;
  if (!user) return <LoginPage />;

  return (
    <div style={{ display: 'flex', height: '100dvh', background: '#08090a', overflow: 'hidden' }}>
      <Sidebar
        isOpen={sidebarOpen}
        onToggle={() => setSidebarOpen(p => !p)}
        onNewChat={handleNewChat}
        user={user}
        onSignOut={handleSignOut}
        conversations={conversations}
        currentChatId={currentChatId}
        onSelectChat={(id) => setCurrentChatId(id)}
        activeMode={activeMode}
        onModeChange={setActiveMode}
      />

      <main
        style={{
          flex: 1, display: 'flex', flexDirection: 'column', minWidth: 0, overflow: 'hidden',
        }}
      >
        <Topbar
          onToggleSidebar={() => setSidebarOpen(p => !p)}
          sidebarOpen={sidebarOpen}
        />
        {activeMode === 'chat' && <ChatPage messages={messages} isTyping={isTyping} onSend={handleSend} />}
        {activeMode === 'ros' && <ROSPage />}
        {activeMode === 'cad' && <CADPage />}
        {activeMode === 'sim' && <SimPage />}
      </main>
    </div>
  );
}
