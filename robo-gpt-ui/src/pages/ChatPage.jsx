import ChatContainer from '../components/ChatContainer';

export default function ChatPage({ messages, isTyping, onSend }) {
    return (
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', minHeight: 0, overflow: 'hidden' }}>
            <ChatContainer messages={messages} isTyping={isTyping} onSend={onSend} />
        </div>
    );
}
