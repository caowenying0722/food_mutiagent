from src.team import TeamMailbox


def test_team_mailbox_sends_request_and_reply_in_same_thread():
    mailbox = TeamMailbox()
    request = mailbox.send(
        sender="lead",
        recipient="safety_reviewer",
        message_type="safety_review",
        content={"plan": "生成控糖食谱"},
    )
    reply = mailbox.reply(
        request,
        sender="safety_reviewer",
        content={"approved": True, "notes": "控制添加糖"},
    )

    assert reply.request_id == request.request_id
    assert reply.in_reply_to == request.request_id
    assert mailbox.inbox("safety_reviewer") == [request]
    assert mailbox.inbox("lead", message_type="reply") == [reply]
    assert mailbox.thread(request.request_id) == [request, reply]


def test_team_mailbox_filters_by_recipient_and_type():
    mailbox = TeamMailbox()
    mailbox.send(
        sender="lead",
        recipient="meal_planner",
        message_type="plan_request",
        content={"goal": "减脂"},
    )
    mailbox.send(
        sender="lead",
        recipient="meal_planner",
        message_type="data_gap",
        content={"missing": "目标热量"},
    )

    assert len(mailbox.inbox("meal_planner")) == 2
    assert len(mailbox.inbox("meal_planner", message_type="data_gap")) == 1
