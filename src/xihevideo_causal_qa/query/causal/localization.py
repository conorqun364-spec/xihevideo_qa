def plan_locator_roles(snapshot, allowed_roles):
    text = snapshot.original_user_query_text.lower()
    preferred = ['action']
    for role, words in (
        ('task', ('procedure', 'task', '步骤', '任务')),
        ('object', ('who', 'which', '是谁', '哪辆')),
        ('ocr', ('text', 'sign', '文字', '标志')),
        ('asr', ('said', 'say', 'speech', '说', '对话')),
        ('sound', ('sound', 'noise', '声音', '响')),
    ):
        if any(word in text for word in words):
            preferred.append(role)
    return tuple(role for role in preferred if role in allowed_roles) or tuple(sorted(allowed_roles)[:1])
