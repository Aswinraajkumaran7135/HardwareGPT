import streamlit as st
import re

st.set_page_config(
    page_title="HardwareGPT",
    page_icon="💻",
    layout="wide"
)

SPECS = {
    "Processor": {
        "Model": "Intel Core i7-12700",
        "Physical cores": "12",
        "Logical processors": "20",
        "Architecture": "x86_64"
    },
    "Memory": {
        "Total RAM": "16 GiB",
        "Memory type": "DDR4",
        "Speed": "3200 MT/s",
        "Slots used": "2 of 4"
    },
    "Storage": {
        "Drive": "Sample NVMe SSD",
        "Capacity": "1 TB",
        "Interface": "PCIe",
        "Filesystem": "ext4"
    },
    "Graphics": {
        "GPU": "NVIDIA GeForce RTX 3060",
        "VRAM": "12 GiB",
        "Driver": "Sample NVIDIA driver"
    },
    "Motherboard": {
        "Manufacturer": "Example Manufacturer",
        "Model": "Sample B660",
        "Socket": "LGA1700"
    },
    "BIOS and Firmware": {
        "Firmware": "UEFI",
        "Version": "Sample 1.0",
        "Secure Boot": "Enabled"
    }
}

def answer(question):
    q = question.lower()

    if re.search(
        r"\b(sudo|password|delete|execute|hack|rm)\b", q
    ):
        return (
            "This read-only demo does not execute commands "
            "or access credentials."
        )

    if "upgrade" in q:
        return (
            "Upgrade compatibility depends on your actual "
            "motherboard, firmware and installed hardware. "
            "Use the local HardwareGPT application to inspect "
            "your system before making a decision."
        )

    if "vram" in q or "gpu" in q or "graphics" in q:
        topic = "Graphics"
    elif "ram" in q or "memory" in q:
        topic = "Memory"
    elif "storage" in q or "disk" in q or "ssd" in q:
        topic = "Storage"
    elif "motherboard" in q:
        topic = "Motherboard"
    elif "bios" in q or "firmware" in q:
        topic = "BIOS and Firmware"
    elif any(x in q for x in [
        "cpu", "processor", "core", "thread"
    ]):
        topic = "Processor"
    elif "hardware" in q or "system" in q:
        return (
            "### Sample system overview\n\n"
            "- Processor: Intel Core i7-12700\n"
            "- Memory: 16 GiB DDR4\n"
            "- Storage: 1 TB NVMe SSD\n"
            "- Graphics: NVIDIA RTX 3060\n\n"
            "Source: Synthetic demonstration dataset."
        )
    else:
        return (
            "This public demo supports questions about CPU, "
            "RAM, GPU, storage, motherboard and BIOS. "
            "For full AI conversations, install the local "
            "HardwareGPT application."
        )

    lines = [
        f"- **{key}:** {value}"
        for key, value in SPECS[topic].items()
    ]

    return (
        f"### {topic}\n\n"
        + "\n".join(lines)
        + "\n\nSource: Synthetic demonstration dataset."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("💻 HardwareGPT")
    st.caption("Linux Hardware Assistant")

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    page = st.radio(
        "Navigation",
        ["AI Assistant", "System Overview"]
        + list(SPECS.keys())
        + ["Security", "About"]
    )

    st.divider()
    st.success("Demo mode active")
    st.caption("Synthetic data • No live AI inference")

    st.link_button(
        "View GitHub Repository",
        "https://github.com/Aswinraajkumaran7135/HardwareGPT",
        use_container_width=True
    )

st.title("HardwareGPT")
st.caption("AI-Powered Linux Hardware Assistant")

st.info(
    "Public demonstration: all hardware specifications "
    "are fictional sample data. This website does not "
    "inspect your device or run a live language model."
)

if page == "AI Assistant":
    selected = None

    if not st.session_state.messages:
        st.header("How can I help you?")
        st.write("Explore the sample hardware configuration.")

        c1, c2 = st.columns(2)

        with c1:
            if st.button(
                "What processor do I have?",
                use_container_width=True
            ):
                selected = "What processor do I have?"

            if st.button(
                "Show my graphics card",
                use_container_width=True
            ):
                selected = "Show my graphics card"

        with c2:
            if st.button(
                "How much RAM do I have?",
                use_container_width=True
            ):
                selected = "How much RAM do I have?"

            if st.button(
                "Show my storage",
                use_container_width=True
            ):
                selected = "Show my storage"

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.text(msg["content"])
            else:
                st.markdown(msg["content"])

    prompt = st.chat_input(
        "Ask about sample hardware...",
        max_chars=500
    )

    question = selected or prompt

    if question:
        st.session_state.messages.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer(question)}
        ])

        st.session_state.messages = (
            st.session_state.messages[-16:]
        )
        st.rerun()

elif page == "System Overview":
    st.header("Sample System Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CPU Cores", "12")
    c2.metric("RAM", "16 GiB")
    c3.metric("Storage", "1 TB")
    c4.metric("GPU VRAM", "12 GiB")

    for category, values in SPECS.items():
        with st.expander(category):
            st.table([
                {"Specification": k, "Value": v}
                for k, v in values.items()
            ])

elif page in SPECS:
    st.header(page)
    st.caption("Source: Synthetic demonstration dataset")

    st.table([
        {"Specification": k, "Value": v}
        for k, v in SPECS[page].items()
    ])

elif page == "Security":
    st.header("Security and Privacy")

    st.success("No system commands executed by this demo")
    st.success("No physical hardware inspection")
    st.success("No access to local Ollama")
    st.success("No application-level persistent chat storage")

    st.write(
        "The full local application implements allow-listed "
        "commands, strict tool validation, evidence provenance, "
        "bounded execution and privacy filtering."
    )

elif page == "About":
    st.header("About HardwareGPT")

    st.write(
        "HardwareGPT is a security-first Python application "
        "for Linux hardware inspection and local AI assistance."
    )

    st.subheader("Full local application")

    st.markdown("""
- Python and Pydantic
- Ollama local language model integration
- Secure hardware inspection
- Evidence-grounded responses
- Hybrid deterministic and AI routing
- Session-based conversation memory
- Streamlit dashboard
- 282 passing automated tests
    """)

    st.warning(
        "The hosted demo uses predefined responses. "
        "Real inspection and AI inference require the "
        "full local application."
    )

st.divider()
st.caption("HardwareGPT v0.1.0 | Public Demo")
